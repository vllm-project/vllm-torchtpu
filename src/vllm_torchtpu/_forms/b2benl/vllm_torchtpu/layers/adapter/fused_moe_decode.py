# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Serve a MoE layer's decode steps with the fused MoE decode kernel.

Under MoE tensor parallelism vLLM computes the shared expert separately, adds
it to the routed output and all-reduces the sum. Expert parallelism with TP
attention (DP 1) ends the same way, so its layers are served too, each rank
with its own expert range. With ``FUSED_MOE_DECODE_KERNEL=1`` an eligible
layer runs ``fused_moe_decode`` under shard_map over the mesh for up to
``FUSED_MOE_DECODE_KERNEL_MAX_TOKENS`` tokens: shared + routed experts and the
all-reduce in one Pallas call per rank.

Arming happens once after the model is loaded (``arm_fused_moe_decode``), when
the shared expert's linears have their final FP8 per-channel layout. For an
armed layer the runner is told it has no shared expert (the kernel owns it),
and ``MoERunner._fused_output_is_reduced`` reports True (see ``VllmMoERunner``
in ``layers/adapter/custom_ops/moe_runner.py``), so vLLM issues neither the
shared MLP nor any all-reduce. Above the token cap the same exported program
computes what the runner would have with the kernel off: the regular GMM MoE
(``fused_moe_func``, as the GMM custom op calls it), the shared expert and one
all-reduce of their sum. The token count is static there, so the branch costs
nothing at run time; branching in torch instead gives the two sides different
graph inputs, which vLLM's per-bucket specialization of one traced graph
refuses (``compilation.shape_variants``).

Two shared-expert conventions are served, each as vLLM's MoERunner computes it
with the kernel off: a shared expert gated by sigmoid(x . w_g) (Qwen3.5,
``expert_gate``) or an ungated ``DeepseekV2MLP`` (GLM-5.2). A
``runner.routed_scaling_factor`` (GLM-5.2: 2.5) scales the ROUTED output only,
before the shared output is added (``_maybe_apply_routed_scale_to_output``);
the op applies it the same way, and arming sets the runner's factor to 1.0,
since the runner would otherwise scale the op's shared + routed sum. A shared
expert the checkpoint leaves unquantized (Qwen3.8-Flash: BF16, TP slice of 80)
is served in BF16, its slice zero-padded to 128 at arming.

An armed layer takes precedence over the adaptive fused EP kernel
(MOE_FUSED_EP_KERNEL_IMPL=adaptive) in VllmFp8MoEMethodTPU.apply_monolithic.
Arming logs, per model, how many layers it declined and why.

With ``FUSED_MOE_DECODE_KERNEL_PADDING_MASK=1`` the target model's armed
layers also take over the two padded-row masks around them: the decoder
layer's zeroing of the MoE input (``kernel_masks_padding``) and
``zero_routing_weights_for_padding``. The op takes this rank's real-row count
from the TPU_MOE_SKIP_PADDED_TOKENS mask as a third column of its rank operand;
the kernel reads rows from that count on as zero hidden states with zero route
weights, and above the token cap the GMM path masks them in XLA first. In the
ALL sequence layout (DP 1, PCP 1) the count equals the decoder layer's
``query_start_loc[-1]``, so the output is bitwise the masked layer's.

Every rank must arm the same layers: the kernel's collectives start at entry,
and a rank serving a layer with the GMM path leaves its peers waiting. Arming
compares a signature across the EP group and raises on any mismatch.
"""

import functools
import os
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec
from torch_tpu._internal.pallas import jax_op

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME, build_ep_mesh, ep_mesh_index
from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    fused_moe_decode as _kernel_body,
)
from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    fused_moe_decode_kernel as _fmd_kernel,
)
from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    plan_weight_ring,
    vmem_bytes,
)
from vllm_torchtpu.kernels.experimental.fused_moe_decode.fused_moe_decode_kernel import (
    ROUTED_BLOCK,
    ar2d_applies,
    ar2d_pad_rows,
    ar2d_split_qlo,
    routed_tile_rows,
)
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.custom_ops.rows_update_op import update_rows_
from vllm_torchtpu.layers.adapter.linear_common import _quantized_matmul_jax
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    fused_moe_func,
    quantize_to_native_fp4_kmajor,
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

FUSED_MOE_DECODE_OP_ATTR = "_fused_moe_decode_op"
_RUNNER_ARMED_ATTR = "_fused_moe_decode_armed"
# On an armed runner and its quant method: the op masks the padded rows itself.
_PADDING_MASK_ATTR = "_fused_moe_decode_padding_mask"
# The shared expert's tensors become non-persistent buffers of the routed layer,
# so they stay module state Dynamo traces like any weight (a tensor reached
# through a plain attribute makes traces of the same graph disagree on inputs).
_SHARED_BUFFERS = (
    "_fmd_w1s",
    "_fmd_s1s",
    "_fmd_w2s",
    "_fmd_s2s",
    "_fmd_wg",
)
# One exported program per distinct closure; the mesh never enters a traced
# frame (ops are built at arming time and only looked up in forward).
_OPS: dict[tuple, Any] = {}
# q38 FP4D: VLLM_TPU_FP4_DECODE_EXPERTS=1 requantizes the TARGET model's armed
# experts at arming from FP8 to FP4 e2m1 (one f32 scale per output channel =
# absmax / 6 of the FP8 dequantization, round to nearest). The kernel streams
# the fp4 weights at half the bytes and widens them to e4m3 at the MXU feed
# (W4A8); above the token cap the GMM path runs them widened to e4m3. Unset or
# '0': off, every program unchanged. The draft (MTP) model's experts stay FP8.
# Readers must require the FP4_ENGAGED log line (the key is a no-op without
# FUSED_MOE_DECODE_KERNEL). Dash use needs the exact-form gates + the IX ruling.
FP4_EXPERTS_ENV = "VLLM_TPU_FP4_DECODE_EXPERTS"
FP4_ENGAGED = "q38 FP4D FP4_DECODE_EXPERTS engaged"
# The requantization ops, one per (mesh, weight), built at arming.
_FP4_OPS: dict[tuple, Any] = {}


def fp4_experts_requested() -> bool:
    """VLLM_TPU_FP4_DECODE_EXPERTS: unset / '' / '0' -> False, '1' -> True, else ValueError."""
    value = os.environ.get(FP4_EXPERTS_ENV, "").strip()
    if value in ("", "0"):
        return False
    if value == "1":
        return True
    raise ValueError(f"{FP4_EXPERTS_ENV}={value!r}: must be unset, 0 or 1")
# q38 MOE1P PRIME-EARLY (fused_moe_decode_kernel.py `_kernel` prime_early): not in
# envs.py, so an unset key leaves the compile-cache factors unchanged; the
# compiler keys it only when set (compilation/tpu_compiler.py).
PRIME_EARLY_ENV = "FUSED_MOE_DECODE_KERNEL_PRIME_EARLY"


def prime_early_enabled() -> bool:
    """FUSED_MOE_DECODE_KERNEL_PRIME_EARLY: unset, "" or "0" off; "1" on; any
    other value raises (fail-closed)."""
    v = os.environ.get(PRIME_EARLY_ENV, "").strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    raise ValueError(f"{PRIME_EARLY_ENV}={v!r}: want unset, 0 or 1")


# q38 BFMOE AR2D-PAD (fused_moe_decode_kernel.py ar2d_pad_rows): not in envs.py,
# so an unset key leaves the compile-cache factors unchanged; the compiler keys
# it only when set (compilation/tpu_compiler.py).
AR2D_PAD_ENV = "FUSED_MOE_DECODE_KERNEL_AR2D_PAD"


def ar2d_pad_enabled() -> bool:
    """FUSED_MOE_DECODE_KERNEL_AR2D_PAD: unset, "" or "0" off; "1" on; any other
    value raises (fail-closed)."""
    v = os.environ.get(AR2D_PAD_ENV, "").strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    raise ValueError(f"{AR2D_PAD_ENV}={v!r}: want unset, 0 or 1")


# q38 BFMOE AR2D-SPLIT (fused_moe_decode_kernel.py ar2d_split_qlo / _ar2d_exchange_split):
# same pattern as AR2D-PAD (unregistered; keyed only when set).
AR2D_SPLIT_ENV = "FUSED_MOE_DECODE_KERNEL_AR2D_SPLIT"


def ar2d_split_enabled() -> bool:
    """FUSED_MOE_DECODE_KERNEL_AR2D_SPLIT: unset, "" or "0" off; "1" on; any
    other value raises (fail-closed)."""
    v = os.environ.get(AR2D_SPLIT_ENV, "").strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    raise ValueError(f"{AR2D_SPLIT_ENV}={v!r}: want unset, 0 or 1")


# q38 BFMOE AR2D-RS (fused_moe_decode_kernel.py _row_rs_2d_exchange): the row_rs
# exit (D1a, HC-1 SP decode) by a two-level row reduce-scatter. Same pattern
# (unregistered; keyed only when set); acts only on calls that take row_rs.
ROW_RS_2D_ENV = "FUSED_MOE_DECODE_KERNEL_ROW_RS_2D"


def row_rs_2d_enabled() -> bool:
    """FUSED_MOE_DECODE_KERNEL_ROW_RS_2D: unset, "" or "0" off; "1" on; any other
    value raises (fail-closed)."""
    v = os.environ.get(ROW_RS_2D_ENV, "").strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    raise ValueError(f"{ROW_RS_2D_ENV}={v!r}: want unset, 0 or 1")


# q38 MOED-2 ROW-EXIT (DMOE-M D1a as a served exchange form): kernel calls at the
# all-to-all buckets take the kernel's row reduce-scatter exit (row_rs, this
# rank's rows of the TP all-reduce) and an XLA all-gather of the rows replaces
# the kernel's own all-gather, so the op's output ([tokens, H] on every rank) is
# unchanged. Same pattern as the keys above (unregistered; keyed only when set).
ROW_EXIT_ENV = "FUSED_MOE_DECODE_ROW_EXIT"


def row_exit_mode() -> str:
    """FUSED_MOE_DECODE_ROW_EXIT: unset, "" or "0" off (returns ""); "xla" on
    (row_rs exit + XLA row all-gather); any other value raises (fail-closed)."""
    v = os.environ.get(ROW_EXIT_ENV, "").strip()
    if v in ("", "0"):
        return ""
    if v == "xla":
        return "xla"
    raise ValueError(f"{ROW_EXIT_ENV}={v!r}: want unset, 0 or xla")


# q38 MOE128 V1 ROUTED-FORM (fused_moe_decode_kernel.py `_kernel` routed modes): the
# routed tuple of the calls the routed gate admits (FOLD on, whole experts,
# FUSED_MOE_DECODE_KERNEL_ROUTED_MIN_TOKENS <= padded rows). Unset, "" or "0": the
# adapter's tuple (ROUTED_BLOCK, routed_tile_rows(m)) exactly as before. "p32" /
# "p64": the piped routed loop at tiles of 32 / 64 rows (MOE96's R32P / R64P).
# "f32" / "f64": the flat piped loop (q38 MOE128 V1 FLAT). Any other value raises
# (fail-closed). Unregistered in envs.py; the compiler keys it only when set
# (compilation/tpu_compiler.py), so unset leaves every key unchanged.
ROUTED_FORM_ENV = "FUSED_MOE_DECODE_KERNEL_ROUTED_FORM"
ROUTED_FORMS = {
    "p32": (8, 32, "table", True, True),
    "p64": (8, 64, "table", True, True),
    "f32": (8, 32, "table", True, "flat"),
    "f64": (8, 64, "table", True, "flat"),
}


def routed_form_key() -> str:
    """FUSED_MOE_DECODE_KERNEL_ROUTED_FORM: "" when unset, "" or "0"; one of
    ROUTED_FORMS' keys; any other value raises."""
    v = os.environ.get(ROUTED_FORM_ENV, "").strip()
    if v in ("", "0"):
        return ""
    if v in ROUTED_FORMS:
        return v
    raise ValueError(f"{ROUTED_FORM_ENV}={v!r}: want unset, 0, or one of {sorted(ROUTED_FORMS)}")


def routed_form() -> tuple | None:
    """The routed tuple FUSED_MOE_DECODE_KERNEL_ROUTED_FORM selects, or None (unset)."""
    k = routed_form_key()
    return ROUTED_FORMS[k] if k else None

def row_exit_applies(tokens, h, i, i_s, experts, n_ranks, weight_dtype, max_tokens, ar2d_min) -> bool:
    """Whether a `tokens`-row call takes the ROW-EXIT form: a kernel call
    (tokens <= max_tokens) of whole 16-row tiles at which every one of the 8
    ranks owns rows of the rows table (tokens // 8 >= 8) and the base exchange
    is the all-to-all (not AR2D)."""
    if not (tokens <= max_tokens and tokens % 16 == 0 and tokens // 8 >= n_ranks == 8):
        return False
    ib, _ = plan_weight_ring(tokens, h, i, i_s, experts, n_ranks, weight_dtype)
    return not ar2d_applies(tokens, h, n_ranks, ar2d_min, whole_experts=ib is None)


def row_exit_gather(y, tokens, axis):
    """The [tokens, H] rows on every rank from each rank's row_rs block y
    ([h_rows, H], rows len_r..h_rows zero): an XLA all-gather over `axis`, then
    each rank's len_r rows in mesh-index order (static slices). = MOEDX
    gather_rows_xla (scratch/moed1/wt_moedx/tests/q38_moed/moedx_rowrs.py)."""
    from vllm_torchtpu.kernels.collectives import tp8_row_rs_ag

    table = tp8_row_rs_ag.check_rows_table(tp8_row_rs_ag.make_rows_table(tokens), tokens)
    g = jax.lax.all_gather(y, axis)
    return jnp.concatenate([g[r, :ln] for r, (_, ln) in enumerate(table)], 0)


# Per rank [[mesh index, first global expert]]: the kernel addresses peers by
# mesh index, and the expert range follows vLLM's EP placement, which is not
# tied to mesh order.
_RANK_BUFFER: Any = None
_RANK_BUFFER_START = 0
_RANK_BUFFER_INDEX: int | None = None


def fused_moe_decode_supported(quant_method: Any) -> bool:
    return getattr(quant_method, FUSED_MOE_DECODE_OP_ATTR, None) is not None


def fused_moe_decode_masks_padding(quant_method: Any) -> bool:
    """Whether the armed op zeroes padded rows' route weights itself
    (FUSED_MOE_DECODE_KERNEL_PADDING_MASK)."""
    return getattr(quant_method, _PADDING_MASK_ATTR, False)


def kernel_masks_padding(moe_block: Any) -> bool:
    """Whether the MoE block's runner (its `experts`, as vLLM's MoE blocks name
    the MoERunner) is armed with FUSED_MOE_DECODE_KERNEL_PADDING_MASK, so the
    caller may pass padded rows unmasked. The runner is then the block's only
    consumer of its input: arming requires the runner to own the shared expert."""
    return getattr(getattr(moe_block, "experts", None), _PADDING_MASK_ATTR, False)


def _gmm_layer(
    x,
    w1,
    w2,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    shared_gate_weight,
    tw,
    ti,
    start,
    *,
    topk,
    shared_gated,
    routed_scale,
):
    """Above the cap: the layer as the runner computes it with the kernel off,
    shared expert + routed GMM MoE (scaled by routed_scale), all-reduced. Per
    rank, inside shard_map."""
    routed = fused_moe_func(
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        None,
        None,
        tw,
        ti,
        jnp.zeros((), jnp.int32) if start is None else start,
        topk=topk,
        activation="silu",
        use_ep=start is not None,
        use_sparse_core=envs.USE_MOE_SPARSE_CORE,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(),
        rhs_quant_dtype=None,
        skip_padded_tokens=envs.TPU_MOE_SKIP_PADDED_TOKENS,
    )
    if routed_scale != 1.0:
        routed = routed * routed_scale
    # Qwen2MoeMLP.forward: FP8 (or, unquantized in the checkpoint, BF16)
    # gate_up / down linears, SiluAndMul, and the sigmoid of the replicated
    # expert_gate linear (DeepseekV2MLP: no gate).
    i_s = shared_w2.shape[0]
    if shared_w1.dtype == jnp.bfloat16:
        gate_up = jnp.dot(x, shared_w1)
        shared = jnp.dot(
            (jax.nn.silu(gate_up[:, :i_s]) * gate_up[:, i_s:]).astype(x.dtype),
            shared_w2,
        )
    else:
        gate_up = _quantized_matmul_jax(x, shared_w1, shared_w1_scale.reshape(-1))
        shared = _quantized_matmul_jax(
            jax.nn.silu(gate_up[:, :i_s]) * gate_up[:, i_s:],
            shared_w2,
            shared_w2_scale.reshape(-1),
        )
    if shared_gated:
        shared = (
            jax.nn.sigmoid(
                jnp.dot(x, shared_gate_weight.reshape(-1, 1).astype(x.dtype))
            )
            * shared
        )
    return jax.lax.psum(shared + routed, EP_AXIS_NAME)


def _layer(
    rank,
    x,
    w1,
    w2,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    shared_gate_weight,
    tw,
    ti,
    *,
    n_ranks,
    topk,
    expert_parallel,
    max_tokens,
    shared_gated=True,
    routed_scale=1.0,
    fold="off",
    routed_min=0,
    ar2d_min=0,
    exact_width=False,
    padding_mask=False,
    prime_early=False,
    ar2d_pad=False,
    ar2d_split=False,
    row_rs=False,
    row_rs_2d=False,
    row_exit="",
    row_exit_axis=EP_AXIS_NAME,
    ar_h8=None,
    routed_form=None,
):
    """Per-rank body of the op: the kernel up to `max_tokens`, GMM MoE above.
    An ungated layer still passes its placeholder shared_gate_weight operand
    (fixed op arity); shared_gated=False ignores it. With fold, kernel calls of
    at least routed_min padded rows (0: none) run the kernel's routed mode.
    padding_mask (needs fold): rank is [1, 3], rank[0, 2] the real-row count;
    rows from it on are computed as zero hidden states with zero route weights.
    row_rs (HC-1 SP decode, off by default; no env key, since the output shape
    changes): the kernel's row reduce-scatter exit, this rank's rows only, in
    the shared rows table's layout (tp8_row_rs_ag.make_rows_table; [rw, H], rw =
    hcrs_row.h_rows, the largest block rounded up to 16); refused above
    max_tokens and on AR2D calls.
    row_exit (q38 MOED-2 ROW-EXIT, FUSED_MOE_DECODE_ROW_EXIT=xla): calls that
    row_exit_applies to run this body with row_rs (AR2D-PAD / AR2D-SPLIT off;
    AR2D-RS's two-level exit if row_rs_2d) and row_exit_gather the rows over
    row_exit_axis; the output is [tokens, H] as without it. Other calls are
    unchanged.
    ar_h8 (q38 L3 D62(b) MFC-AR, VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS; None =
    off) is moe_ar_h8.config(): kernel buckets it engages emit the kernel's
    partial (partial_sum; AR2D / AR2D-PAD / AR2D-SPLIT / ROW-EXIT off there)
    and H8 or an XLA psum (VLLM_TPU_MOE_DECODE_AR_REDUCE) reduces it in the
    same program; other buckets are unchanged.
    routed_form (q38 MOE128 V1, FUSED_MOE_DECODE_KERNEL_ROUTED_FORM; None = off):
    the routed tuple of calls the routed gate admits, in place of
    (ROUTED_BLOCK, routed_tile_rows(m))."""
    # q38 MFC-AR: static per bucket; off (ar_h8 None) touches no MFC-AR name.
    ps = False
    if ar_h8 is not None and not row_rs and x.shape[0] <= max_tokens:
        from vllm_torchtpu.kernels.collectives import moe_ar_h8

        ps = moe_ar_h8.engaged(x.shape[0], x.shape[1], x.dtype, ar_h8)
    if row_exit and not row_rs and not ps:
        if row_exit_applies(
            x.shape[0],
            x.shape[1],
            w2.shape[1],
            shared_w2.shape[0],
            w2.shape[0],
            n_ranks,
            w1.dtype,
            max_tokens,
            ar2d_min,
        ):
            logger.info("q38 MOED-2 ROW-EXIT engaged for %d tokens", x.shape[0])
            y = _layer(
                rank,
                x,
                w1,
                w2,
                w1_scale,
                w2_scale,
                shared_w1,
                shared_w1_scale,
                shared_w2,
                shared_w2_scale,
                shared_gate_weight,
                tw,
                ti,
                n_ranks=n_ranks,
                topk=topk,
                expert_parallel=expert_parallel,
                max_tokens=max_tokens,
                shared_gated=shared_gated,
                routed_scale=routed_scale,
                fold=fold,
                routed_min=routed_min,
                ar2d_min=ar2d_min,
                exact_width=exact_width,
                padding_mask=padding_mask,
                prime_early=prime_early,
                row_rs=True,
                row_rs_2d=row_rs_2d,
                routed_form=routed_form,
            )
            return row_exit_gather(y, x.shape[0], row_exit_axis)
    start = rank[0, 1] if expert_parallel else None
    if row_rs and x.shape[0] > max_tokens:
        raise ValueError(f"row_rs needs the kernel (tokens {x.shape[0]} > max_tokens {max_tokens})")
    if x.shape[0] > max_tokens:
        if padding_mask:
            # The decoder layer's mask and zero_routing_weights_for_padding.
            keep = (jnp.arange(x.shape[0]) < rank[0, 2])[:, None]
            x = jnp.where(keep, x, jnp.zeros_like(x))
            tw = jnp.where(keep, tw, jnp.zeros_like(tw))
        if w1.dtype == jnp.float4_e2m1fn:
            # q38 FP4D: the GMM path runs the fp4 values widened to e4m3
            # (exact: every e2m1 value is an e4m3 value) with the same scales.
            w1, w2 = w1.astype(jnp.float8_e4m3fn), w2.astype(jnp.float8_e4m3fn)
        return _gmm_layer(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            shared_w1,
            shared_w1_scale,
            shared_w2,
            shared_w2_scale,
            shared_gate_weight,
            tw,
            ti,
            start,
            topk=topk,
            shared_gated=shared_gated,
            routed_scale=routed_scale,
        )
    # Trace-time, once per token bucket: the evidence that the kernel serves
    # this shape, and in which mode (the kernel's name carries it too).
    ib, nb = plan_weight_ring(
        x.shape[0] + (-x.shape[0]) % 16,
        x.shape[1],
        w2.shape[1],
        shared_w2.shape[0],
        w2.shape[0],
        n_ranks,
        w1.dtype,
    )
    m = x.shape[0] + (-x.shape[0]) % 16
    routed = (
        (routed_form or (ROUTED_BLOCK, routed_tile_rows(m)))
        if fold != "off" and ib is None and 0 < routed_min <= m
        else None
    )
    ar2d = ar2d_applies(m, x.shape[1], n_ranks, ar2d_min, whole_experts=ib is None)
    pe = {"prime_early": True} if prime_early else {}
    qlo = None
    if ps:
        # q38 MFC-AR: the kernel call runs no exchange; the reduce follows it.
        ar2d = ar2d_split = ar2d_pad = False
        pe["partial_sum"] = True
        logger.info(
            "q38 MFC-AR engaged for %d tokens: fused MoE decode emits its partial "
            "(partial_sum, no in-kernel all-reduce); %s reduces it (wire %s, %s=%d)",
            x.shape[0],
            "XLA psum" if ar_h8[1] == "xla" else "H8",
            ar_h8[1],
            "VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS",
            ar_h8[0],
        )
    if row_rs:
        ar2d_split = ar2d_pad = False  # the row exit runs the all-to-all (flat or two-level), never AR2D
        if row_rs_2d:
            logger.info(
                "q38 BFMOE AR2D-RS engaged for %d tokens (two-level row reduce-scatter exit)", x.shape[0]
            )
    if ar2d_split:
        if fold == "off":
            raise ValueError(f"{AR2D_SPLIT_ENV}=1 needs FUSED_MOE_DECODE_KERNEL_FOLD")
        pe["ar2d_split"] = True
        qlo = None if ar2d else ar2d_split_qlo(m, x.shape[1], n_ranks, ar2d_min, whole_experts=ib is None)
        if qlo is not None:
            ar2d = True
            logger.info(
                "q38 BFMOE AR2D-SPLIT engaged for %d tokens (row quarters %d + %d, AR2D exchange)",
                x.shape[0],
                qlo,
                m // 2 - qlo,
            )
    if ar2d_pad:
        if fold == "off":
            raise ValueError(f"{AR2D_PAD_ENV}=1 needs FUSED_MOE_DECODE_KERNEL_FOLD")
        pe["ar2d_pad"] = True
        m_ap = None if qlo is not None else ar2d_pad_rows(x.shape[0], x.shape[1], n_ranks, ar2d_min, ib is None)
        if m_ap is not None:
            ar2d = True
            logger.info(
                "q38 BFMOE AR2D-PAD engaged for %d tokens (padded to %d rows, AR2D exchange)",
                x.shape[0],
                m_ap,
            )
    if prime_early:
        logger.info("q38 MOE1P PRIME-EARLY engaged for %d tokens", x.shape[0])
    logger.info(
        "Fused MoE decode kernel traced for %d tokens (%s, ring %d, %s, %s%s)",
        x.shape[0],
        "whole experts" if ib is None else f"blocked ib={ib}",
        nb,
        "dense" if routed is None else f"routed block {routed[0]} tile {routed[1]}"
        + ("" if len(routed) == 2 else f" lists {routed[2]} store_all {routed[3]} pipelined {routed[4]}"),
        "partial exit (MFC-AR)" if ps else ("AR2D exchange" if ar2d else "all-to-all exchange"),
        (", row-RS exit (two-level)" if row_rs_2d else ", row-RS exit") if row_rs else "",
    )
    if row_rs and ar2d:
        raise ValueError(f"row_rs is not built for AR2D calls ({m} rows)")
    if fold != "off":
        # Operands as stored: per-call reshapes are XLA ops of their own.
        out = _kernel_body(
            rank,
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            shared_w1,
            shared_w1_scale,
            shared_w2,
            shared_w2_scale,
            shared_gate_weight if shared_gated else None,
            tw,
            ti,
            n_ranks=n_ranks,
            expert_start="rank" if expert_parallel else None,
            routed_scale=routed_scale,
            fold=True,
            gate_in_kernel=fold == "kernel",
            routed=routed,
            ar2d_min_tokens=ar2d_min,
            exact_width=exact_width,
            valid_rows=padding_mask,
            **pe,
            **({"row_rs": True} if row_rs else {}),
            **({"row_rs_2d": True} if row_rs and row_rs_2d else {}),
        )
        return _mfcar_reduce(out, ar_h8) if ps else out
    assert not padding_mask, "padding_mask needs fold"
    out = _kernel_body(
        rank[0, :1],
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        shared_w1,
        shared_w1_scale.reshape(1, -1),
        shared_w2,
        shared_w2_scale.reshape(1, -1),
        shared_gate_weight.reshape(-1, 1) if shared_gated else None,
        tw,
        ti,
        n_ranks=n_ranks,
        expert_start=start,
        routed_scale=routed_scale,
        ar2d_min_tokens=ar2d_min,
        exact_width=exact_width,
        **pe,
        **({"row_rs": True} if row_rs else {}),
    )
    return _mfcar_reduce(out, ar_h8) if ps else out


def _mfcar_reduce(out, ar_h8):
    """q38 MFC-AR: this rank's all-reduce of the kernel's [tokens, H] bf16
    partial (H8 or XLA psum per ar_h8), over the EP axis."""
    from vllm_torchtpu.kernels.collectives import moe_ar_h8

    return moe_ar_h8.reduce_partial(out, axis=EP_AXIS_NAME, cfg=ar_h8)


def _build_op(
    mesh,
    n_ranks: int,
    topk: int,
    expert_parallel: bool,
    max_tokens: int,
    shared_gated: bool = True,
    routed_scale: float = 1.0,
    padding_mask: bool = False,
    fp4: bool = False,
    ar_h8: tuple | None = None,
    ar2d: bool = True,
):
    """The op for one closure. ``ar_h8`` (q38 L3 D62(b) MFC-AR) is
    _mfcar_config(mesh), computed once at arming; None (the default, flag
    unset) leaves the key and the closure exactly as without MFC-AR."""
    fold = envs.FUSED_MOE_DECODE_KERNEL_FOLD
    routed_min = envs.FUSED_MOE_DECODE_KERNEL_ROUTED_MIN_TOKENS
    # ar2d False (see _ar2d_allowed): every call takes the all-to-all exchange.
    ar2d_min = envs.FUSED_MOE_DECODE_KERNEL_AR2D_MIN_TOKENS if ar2d else 0
    exact_width = envs.FUSED_MOE_DECODE_EXACT_WIDTH
    prime_early = prime_early_enabled()
    ar2d_pad = ar2d_pad_enabled()
    ar2d_split = ar2d_split_enabled()
    row_rs_2d = row_rs_2d_enabled()
    row_exit = row_exit_mode()
    routed_form_name = routed_form_key()
    key = (
        id(mesh),
        n_ranks,
        topk,
        expert_parallel,
        max_tokens,
        shared_gated,
        routed_scale,
        fold,
        routed_min,
        ar2d_min,
        exact_width,
        padding_mask,
        fp4,
    ) + (("prime_early",) if prime_early else ()) + (("ar2d_pad",) if ar2d_pad else ()) + (
        ("ar2d_split",) if ar2d_split else ()
    ) + (("row_rs_2d",) if row_rs_2d else ()) + ((("row_exit", row_exit),) if row_exit else ()) + (
        (("routed_form", routed_form_name),) if routed_form_name else ()
    )
    # q38 L3 D62(b) MFC-AR (VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS): joins the key
    # and the closure only when set, so with it unset both are unchanged.
    if ar_h8 is not None:
        key = key + (("q38_mfcar",) + ar_h8,)
    op = _OPS.get(key)
    if op is not None:
        return op
    spec = PartitionSpec(EP_AXIS_NAME)
    local = functools.partial(
        _layer,
        n_ranks=n_ranks,
        topk=topk,
        expert_parallel=expert_parallel,
        max_tokens=max_tokens,
        shared_gated=shared_gated,
        routed_scale=routed_scale,
        fold=fold,
        routed_min=routed_min,
        ar2d_min=ar2d_min,
        exact_width=exact_width,
        padding_mask=padding_mask,
        **({"prime_early": True} if prime_early else {}),
        **({"ar2d_pad": True} if ar2d_pad else {}),
        **({"ar2d_split": True} if ar2d_split else {}),
        **({"row_rs_2d": True} if row_rs_2d else {}),
        **({"row_exit": row_exit} if row_exit else {}),
        **({"routed_form": ROUTED_FORMS[routed_form_name]} if routed_form_name else {}),
        **({} if ar_h8 is None else {"ar_h8": ar_h8}),
    )
    if prime_early:
        logger.info("q38 MOE1P PRIME-EARLY ARMED: %s=1 (weight ring primed before the prologue)", PRIME_EARLY_ENV)
    if routed_form_name:
        logger.info(
            "q38 MOE128 ROUTED-FORM ARMED: %s=%s (routed calls run %s)",
            ROUTED_FORM_ENV,
            routed_form_name,
            ROUTED_FORMS[routed_form_name],
        )
    if row_exit:
        logger.info(
            "q38 MOED-2 ROW-EXIT ARMED: %s=%s (all-to-all kernel calls of >= 64 rows, whole 16-row tiles: row reduce-scatter exit + XLA row all-gather)",
            ROW_EXIT_ENV,
            row_exit,
        )
    if row_rs_2d:
        logger.info("q38 BFMOE AR2D-RS ARMED: %s=1 (row_rs calls use the two-level row reduce-scatter exit)", ROW_RS_2D_ENV)
    if ar2d_split:
        logger.info(
            "q38 BFMOE AR2D-SPLIT ARMED: %s=1 (calls with m %% 64 == 32 at or above AR2D_MIN %d run AR2D with unequal row quarters)",
            AR2D_SPLIT_ENV,
            ar2d_min,
        )
    if ar2d_pad:
        logger.info(
            "q38 BFMOE AR2D-PAD ARMED: %s=1 (calls with m %% 64 != 0 at or above AR2D_MIN %d pad to 64 rows, AR2D exchange)",
            AR2D_PAD_ENV,
            ar2d_min,
        )

    # torch_tpu infers static arguments from annotations: every operand is a
    # jax.Array. Per-rank operands are sharded on axis 0; the gate is replicated.
    def fn(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        shared_w1: jax.Array,
        shared_w1_scale: jax.Array,
        shared_w2: jax.Array,
        shared_w2_scale: jax.Array,
        shared_gate_weight: jax.Array,
        tw: jax.Array,
        ti: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        body = jax.shard_map(
            lambda *a: local(a[-1], *a[:-1]),
            mesh=mesh,
            in_specs=(spec,) * 9 + (PartitionSpec(), spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )
        return body(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            shared_w1,
            shared_w1_scale,
            shared_w2,
            shared_w2_scale,
            shared_gate_weight,
            tw,
            ti.astype(jnp.int32),
            rank,
        )

    name = "pallas::fused_moe_decode" + (f"_{len(_OPS)}" if _OPS else "")
    # torch_tpu types the partition specs as tuples of axis names, but takes
    # (and fused_moe_ep passes) jax PartitionSpecs.
    # pyrefly: ignore[no-matching-overload]
    op = jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=(spec,) * 9 + (PartitionSpec(), spec, spec, spec),
        output_partition_specs=spec,
    )

    def _fake(x, *_args, **_kwargs):
        return torch.empty_like(x)

    op.register_fake(_fake)
    _OPS[key] = op
    return op


def _mfcar_config(mesh) -> tuple | None:
    """q38 MFC-AR's static config for this EP mesh (moe_ar_h8.config: N, wire,
    H8 pairs, H8 row cap), or None when VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS is
    unset (then nothing is imported). Raises when it is set but cannot apply
    (reducer h8 without VLLM_TPU_DECODE_TP_AR)."""
    if not os.environ.get("VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS", "").strip():
        return None
    from vllm_torchtpu.kernels.collectives import moe_ar_h8

    return moe_ar_h8.config(_mesh_device_ids(mesh)) if moe_ar_h8.reducer() == "h8" else moe_ar_h8.config(())


def _mesh_device_ids(mesh) -> tuple[int, ...]:
    """q38 MFC-AR: the EP mesh's TPU device ids in mesh order (H8's chip pairs),
    from the mesh's devices, or, for devices without an id, as the decode
    all-reduce op takes them (tp_ar_decode.arm: ep_device_ids in
    _ep_mesh_order)."""
    seen = tuple(getattr(d, "id", None) for d in mesh.devices.flat)
    if all(i is not None for i in seen):
        return tuple(int(i) for i in seen)
    from vllm_torchtpu.distributed.ep_mesh import _ep_mesh_order, ep_device_ids

    unordered = ep_device_ids()
    if unordered is None:
        raise RuntimeError("VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS set but EP is off (no EP device ids)")
    return tuple(int(unordered[e]) for e in _ep_mesh_order(unordered))


def _shared_mlp_is_ungated_silu(mlp) -> bool:
    """A shared expert with no gate of its own: gate_up -> SiluAndMul -> down
    (vLLM's DeepseekV2MLP, GLM-5.2's shared expert), nothing else in forward."""
    from vllm.model_executor.layers.activation import SiluAndMul

    return (
        type(mlp).__name__ == "DeepseekV2MLP"
        and isinstance(getattr(mlp, "act_fn", None), SiluAndMul)
        and getattr(mlp, "expert_gate", None) is None
    )


def pad_shared_intermediate(
    w1: torch.Tensor, w2: torch.Tensor, i_pad: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad a shared-expert slice's intermediate size to i_pad: w1 [h, 2 i_s]
    (gate | up) to [h, 2 i_pad] (gate | 0 | up | 0), w2 [i_s, h] to [i_pad, h].
    Exact: a padded column has gate = up = 0, so SiLU(0) * 0 = 0 meets a zero
    row of w2. The kernel slices gate and up at lane-aligned offsets only
    (Qwen3.8-Flash at TP8: i_s = 640 / 8 = 80, padded to 128)."""
    h, two_i_s = w1.shape
    i_s = two_i_s // 2
    if i_pad == i_s:
        return w1, w2
    pad1 = w1.new_zeros((h, i_pad - i_s))
    w1 = torch.cat([w1[:, :i_s], pad1, w1[:, i_s:], pad1], dim=1).contiguous()
    w2 = torch.cat([w2, w2.new_zeros((i_pad - i_s, w2.shape[1]))], dim=0)
    return w1, w2.contiguous()


def _is_flipped_bf16_linear(linear) -> bool:
    """An unquantized linear stored K-major ([in, out]) by
    VllmUnquantizedLinearMethod: BF16 weight, no scale, no bias."""
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

    weight = getattr(linear, "weight", None)
    return (
        weight is not None
        and weight.dtype == torch.bfloat16
        and weight.dim() == 2
        and getattr(linear, WEIGHT_FLIPPED_ATTR, False)
        and getattr(linear, "weight_scale", None) is None
        and getattr(linear, "weight_scale_inv", None) is None
        and getattr(linear, "bias", None) is None
    )


def _shared_slice(runner, why: list | None = None) -> tuple | None:
    """This rank's shared-expert tensors in the kernel's layout, or None (with
    the reason appended to `why`). The last entry, the gate weight, is None for
    an ungated shared expert.

    Two storage layouts: FP8 per-channel (K-major weight, 1-D scale), handed
    over as stored; or BF16 (unquantized in the checkpoint, Qwen3.8-Flash),
    copied with its intermediate zero-padded to a multiple of 128 and unit
    scales the kernel ignores."""
    why = [] if why is None else why
    shared = getattr(runner, "_shared_experts", None)
    mlp = getattr(shared, "_layer", None)
    if mlp is None:
        why.append("no shared expert module")
        return None
    gate_up = getattr(mlp, "gate_up_proj", None)
    down = getattr(mlp, "down_proj", None)
    gate = getattr(mlp, "expert_gate", None)
    if gate_up is None or down is None:
        why.append(f"shared expert {type(mlp).__name__} has no gate_up/down_proj")
        return None
    if gate is None and not _shared_mlp_is_ungated_silu(mlp):
        why.append(f"ungated shared expert {type(mlp).__name__} not DeepseekV2MLP")
        return None
    shared_gate_weight = None if gate is None else getattr(gate, "weight", None)
    if gate is not None and (
        shared_gate_weight is None
        or getattr(gate, "bias", None) is not None
        or shared_gate_weight.dim() != 2
        or 1 not in tuple(shared_gate_weight.shape)
    ):
        why.append(
            "shared expert gate not a bias-free [1, h] / [h, 1] linear: "
            f"{None if shared_gate_weight is None else tuple(shared_gate_weight.shape)}"
        )
        return None
    if _is_flipped_bf16_linear(gate_up) and _is_flipped_bf16_linear(down):
        w1, w2 = gate_up.weight.data, down.weight.data
        i_s = w2.shape[0]
        if tuple(w1.shape) != (w2.shape[1], 2 * i_s):
            why.append(f"BF16 shared expert shapes {tuple(w1.shape)} {tuple(w2.shape)}")
            return None
        w1, w2 = pad_shared_intermediate(w1, w2, -(-i_s // 128) * 128)
        return (
            w1,
            torch.ones(w1.shape[1], dtype=torch.float32, device=w1.device),
            w2,
            torch.ones(w2.shape[1], dtype=torch.float32, device=w1.device),
            None if shared_gate_weight is None else shared_gate_weight.data,
        )
    shared_w1, shared_w1_scale = (
        getattr(gate_up, "weight", None),
        getattr(gate_up, "weight_scale", None),
    )
    shared_w2, shared_w2_scale = (
        getattr(down, "weight", None),
        getattr(down, "weight_scale", None),
    )
    if (
        shared_w1 is None
        or shared_w1_scale is None
        or shared_w2 is None
        or shared_w2_scale is None
    ):
        why.append(
            "shared expert neither FP8 with weight_scale nor flipped BF16 "
            f"(gate_up {getattr(shared_w1, 'dtype', None)})"
        )
        return None
    # Per-channel FP8 linears are stored K-major ([in, out]) with a 1-D scale.
    if (
        shared_w1_scale.dim() != 1
        or shared_w2_scale.dim() != 1
        or shared_w1.dtype != torch.float8_e4m3fn
    ):
        why.append(
            f"shared expert FP8 scales not per-channel ({shared_w1.dtype}, "
            f"scale {tuple(shared_w1_scale.shape)} / {tuple(shared_w2_scale.shape)})"
        )
        return None
    # Hand over the parameters themselves, never torch views of them: a view
    # passed to the op is re-materialized by an eager as_strided program on
    # every call (measured: one per layer per step, ~48 us of host dispatch
    # each). The kernel's [1, N] / [H, 1] shapes are made inside the program.
    return (
        shared_w1.data,
        shared_w1_scale.data,
        shared_w2.data,
        shared_w2_scale.data,
        None if shared_gate_weight is None else shared_gate_weight.data,
    )


def _admit(
    runner, n_ranks: int, why: list | None = None
) -> tuple[tuple, bool, float] | None:
    """(shared-expert tensors, expert_parallel, routed scale) for an eligible
    layer, else None, with the reason appended to `why`."""
    why = [] if why is None else why
    result = _admit_checked(runner, n_ranks, why)
    if result is None and not why:
        why.append("unknown")
    return result


def _admit_checked(runner, n_ranks: int, why: list) -> tuple[tuple, bool, float] | None:
    from vllm.distributed import get_tensor_model_parallel_world_size

    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU

    cfg = runner.moe_config
    par = cfg.moe_parallel_config
    qm = runner._quant_method
    layer = runner.routed_experts
    expert_parallel = bool(par.use_ep)
    if expert_parallel:
        sharded_ok = par.ep_size == n_ranks and par.dp_size == 1
    else:
        sharded_ok = par.tp_size == n_ranks
    # TP attention over the whole mesh: every rank holds every token and one
    # shared-expert slice, and MoERunner runs no DP/PCP collective after the op.
    tp_world = get_tensor_model_parallel_world_size()
    sharded_ok = sharded_ok and tp_world == n_ranks
    if not isinstance(qm, VllmFp8MoEMethodTPU):
        why.append(f"quant method {type(qm).__name__}")
        return None
    if not sharded_ok:
        why.append(
            f"parallelism (use_ep {expert_parallel}, ep {par.ep_size}, dp "
            f"{par.dp_size}, moe tp {par.tp_size}, tp world {tp_world}, mesh "
            f"{n_ranks})"
        )
        return None
    if qm._tpu_activation_str != "silu":
        why.append(f"activation {qm._tpu_activation_str}")
        return None
    if getattr(layer, "w13_bias", None) is not None or (
        getattr(layer, "w2_bias", None) is not None
    ):
        why.append("expert bias")
        return None
    if getattr(cfg, "is_sequence_parallel", False) or getattr(
        cfg, "skip_final_all_reduce", False
    ):
        why.append("sequence parallel / skip_final_all_reduce")
        return None
    if (
        runner.routed_input_transform is not None
        or runner.routed_output_transform is not None
    ):
        why.append("routed input/output transform")
        return None
    if runner.shared_expert_gate is not None:
        # The gate lives on the runner only when the model fuses or replicates
        # its shared expert outside the runner; not served.
        why.append("runner-level shared_expert_gate")
        return None
    routed_scale = float(getattr(runner, "routed_scaling_factor", 1.0))
    if routed_scale != 1.0 and getattr(cfg, "in_dtype", None) == torch.float16:
        # FP16: vLLM divides the shared output instead; not mirrored here.
        why.append("routed scale under FP16")
        return None
    shared = _shared_slice(runner, why)
    if shared is None:
        return None
    shared_w1, _, shared_w2, _, shared_gate_weight = shared
    w1, w2 = layer.w13_weight, layer.w2_weight
    w1_scale, w2_scale = layer.w13_weight_scale_inv, layer.w2_weight_scale_inv
    e, h, two_i = w1.shape
    i = two_i // 2
    i_s = shared_w2.shape[0]  # the shared expert is a TP slice, even under EP
    # The kernel pads the all-reduce chunk (h / n_ranks) to whole lanes itself.
    if (
        w1.dtype != torch.float8_e4m3fn
        or tuple(w2.shape) != (e, i, h)
        or tuple(w1_scale.shape) != (e, 1, 1, two_i)
        or tuple(w2_scale.shape) != (e, 1, 1, h)
        or i % 128
        or h % 512
        or i_s % 128
        or i_s > i
        or tuple(shared_w1.shape) != (h, 2 * i_s)
        or (shared_gate_weight is not None and shared_gate_weight.numel() != h)
    ):
        why.append(
            f"shapes (w13 {tuple(w1.shape)} {w1.dtype}, w2 {tuple(w2.shape)}, "
            f"scales {tuple(w1_scale.shape)} / {tuple(w2_scale.shape)}, shared w1 "
            f"{tuple(shared_w1.shape)}, i_s {i_s})"
        )
        return None
    return shared, expert_parallel, routed_scale


def _check_vmem(max_tokens: int, layer, i_s: int, n_ranks: int) -> None:
    """Refuse a token cap the kernel cannot be built for, at arming rather than
    as a Mosaic VMEM error when the first bucket above it compiles."""
    e, h, two_i = layer.w13_weight.shape
    weight_dtype = jnp.dtype(str(layer.w13_weight.dtype).removeprefix("torch."))
    m = max_tokens + (-max_tokens) % 16
    routed_min = envs.FUSED_MOE_DECODE_KERNEL_ROUTED_MIN_TOKENS
    routed = (
        (routed_form() or (ROUTED_BLOCK, routed_tile_rows(m)))
        if envs.FUSED_MOE_DECODE_KERNEL_FOLD != "off" and 0 < routed_min <= m
        else None
    )
    need = vmem_bytes(
        max_tokens,
        h,
        two_i // 2,
        i_s,
        e,
        n_ranks,
        weight_dtype,
        routed=routed,
        ar2d_min_tokens=envs.FUSED_MOE_DECODE_KERNEL_AR2D_MIN_TOKENS,
    )
    have = pltpu.get_tpu_info().vmem_capacity_bytes
    if need > have:
        raise ValueError(
            f"FUSED_MOE_DECODE_KERNEL_MAX_TOKENS={max_tokens} needs "
            f"{need / 2**20:.1f} MiB of VMEM for this layer (experts {e}, "
            f"hidden {h}, intermediate {two_i // 2}, {n_ranks} ranks) and the "
            f"TPU has {have / 2**20:.1f} MiB; lower it."
        )


def _check_same_arming_on_every_rank(signature: tuple, what: str) -> None:
    """Raise unless every EP rank computed the same arming signature: a rank
    that serves a layer with the GMM path while its peers run the kernel hangs
    the slice, so failing at load with every rank's answer is the safe outcome."""
    from vllm_torchtpu.distributed.ep_mesh import get_ep_group

    group = get_ep_group()
    if group is None:
        return
    gathered: list = [None] * int(group.world_size)
    torch.distributed.all_gather_object(gathered, signature, group=group.cpu_group)
    if any(g != gathered[0] for g in gathered):
        summary = sorted({(len(g[1]), str(g)[:120]) for g in gathered})
        raise RuntimeError(
            f"fused MoE decode kernel ({what}): EP ranks disagree on which layers "
            f"to arm; refusing to serve a collective kernel on some ranks only: "
            f"{summary}"
        )


_AR2D_MEMBERS = _fmd_kernel._AR2D_RANKS


def ar2d_partners(device_ids) -> tuple[tuple[int, int, int], ...]:
    """Returns AR2D's partner device ids (mate, x, y) at each EP mesh index."""
    # fused_moe_decode_kernel._ar2d_exchange pairs mesh index ``me`` with
    # ``me ^ 1``, ``me ^ 2`` and ``me ^ 4``; ``device_ids`` are the global TPU
    # device ids in mesh order.
    ids = tuple(int(d) for d in device_ids)
    return tuple((ids[me ^ 1], ids[me ^ 2], ids[me ^ 4]) for me in range(len(ids)))


def ar2d_partner_problem(device_ids) -> str | None:
    """Says why AR2D's partners are not the chip mate and two ICI neighbours."""
    # Device ``d`` is core ``d % 2`` of chip ``d // 2``. Chip ``c`` of the
    # 2x2x1 tray sits at ``(c & 1, c >> 1)``: its direct neighbours are
    # ``c ^ 1`` and ``c ^ 2``, and ``c ^ 3`` is the diagonal. The mesh-index
    # partners match that only while the EP mesh is in device-id order.
    ids = tuple(int(d) for d in device_ids)
    if len(ids) != _AR2D_MEMBERS or len(set(ids)) != len(ids):
        return f"EP mesh device ids {ids} are not {_AR2D_MEMBERS} distinct devices"
    if sorted(d // 2 for d in ids) != sorted(c for c in range(4) for _ in range(2)):
        return f"EP mesh device ids {ids} are not 4 chips x 2 cores"
    for me, (mate, x, y) in enumerate(ar2d_partners(ids)):
        chip = ids[me] // 2
        if mate // 2 != chip:
            return (
                f"mesh {me} (device {ids[me]}): mate device {mate} is on chip "
                f"{mate // 2}, not {chip}"
            )
        if {x // 2 ^ chip, y // 2 ^ chip} != {1, 2}:
            return (
                f"mesh {me} (device {ids[me]}, chip {chip}): x/y partners devices "
                f"{x}, {y} on chips {x // 2}, {y // 2}, not the direct neighbours "
                f"{chip ^ 1}, {chip ^ 2}"
            )
    return None


def _ep_mesh_device_ids() -> tuple[int, ...] | None:
    """Returns the EP mesh's global device ids in mesh order."""
    from vllm_torchtpu.distributed.ep_mesh import ep_device_ids, ep_rank_order

    # Both gather over the EP group: every rank arms in the same order.
    device_ids, order = ep_device_ids(), ep_rank_order()
    if device_ids is None or order is None:
        return None
    return tuple(int(device_ids[e]) for e in order)


def _ar2d_allowed(n_ranks: int, what: str) -> bool:
    """Decides whether the layers may take AR2D, from its partners' placement."""
    if (
        not envs.FUSED_MOE_DECODE_KERNEL_AR2D_CHECK
        or envs.FUSED_MOE_DECODE_KERNEL_AR2D_MIN_TOKENS <= 0
        or n_ranks != _AR2D_MEMBERS
    ):
        return True
    device_ids = _ep_mesh_device_ids()
    if device_ids is None:
        problem, partners = "no EP group device ids", None
    else:
        problem, partners = ar2d_partner_problem(device_ids), ar2d_partners(device_ids)
    if problem is not None:
        logger.warning(
            "Fused MoE decode kernel: AR2D declined for the %s (all-to-all "
            "exchange instead): %s; mesh device ids %s, partners (mate, x, y) by "
            "mesh index %s",
            what,
            problem,
            device_ids,
            partners,
        )
        return False
    logger.info(
        "Fused MoE decode kernel: AR2D partners of the %s checked: mesh device "
        "ids %s, partners (mate, x, y) by mesh index %s",
        what,
        device_ids,
        partners,
    )
    return True


def _padding_mask_declined() -> str | None:
    """Why FUSED_MOE_DECODE_KERNEL_PADDING_MASK cannot apply, or None."""
    if envs.FUSED_MOE_DECODE_KERNEL_FOLD == "off":
        return "needs FUSED_MOE_DECODE_KERNEL_FOLD"
    if not envs.TPU_MOE_SKIP_PADDED_TOKENS or token_padding._padding_state is None:
        return "needs TPU_MOE_SKIP_PADDED_TOKENS=1 (the real-row count is its mask's)"
    from vllm.distributed.parallel_state import get_dp_group

    from vllm_torchtpu.distributed.pcp import get_pcp_group

    for name, group in (("DP", get_dp_group()), ("PCP", get_pcp_group())):
        if group is not None and int(group.world_size) > 1:
            # zero_routing_weights_for_padding gathers the ranks' masks there.
            return f"{name} {int(group.world_size)} > 1"
    return None


def _fp4_requant_local(w, s):
    """q38 FP4D: one rank's FP8 experts [e, K, N] with per-output-channel f32
    scales [e, 1, 1, N] -> FP4 e2m1 [e, K, N] (round to nearest, clipped to
    +-6) and fresh per-output-channel scales [e, 1, 1, N] = absmax / 6 of the
    float32 dequantization (quantize_to_native_fp4_kmajor, one block = all K)."""
    f = w.astype(jnp.float32) * s.astype(jnp.float32).reshape(s.shape[0], 1, s.shape[-1])
    return quantize_to_native_fp4_kmajor(f, block=w.shape[1], pack=False)


def _fp4_requant_fn(mesh):
    """The requantization over the EP mesh: every rank converts its own experts."""
    spec = PartitionSpec(EP_AXIS_NAME)

    def fn(w: jax.Array, s: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jax.shard_map(
            _fp4_requant_local,
            mesh=mesh,
            in_specs=(spec, spec),
            out_specs=(spec, spec),
            check_vma=False,
        )(w, s)

    return fn


def _requantize_fp4(layer, mesh) -> None:
    """q38 FP4D: replace an armed layer's FP8 experts and scales by FP4 ones
    (torch receives fp4 as float4_e2m1fn_x2, two values per byte)."""
    spec = PartitionSpec(EP_AXIS_NAME)
    out = {}
    for name in ("w13", "w2"):
        key = (id(mesh), name)
        op = _FP4_OPS.get(key)
        if op is None:
            # pyrefly: ignore[no-matching-overload]
            op = jax_op(
                f"pallas::q38_fp4d_requant_{name}" + (f"_{len(_FP4_OPS)}" if _FP4_OPS else ""),
                _fp4_requant_fn(mesh),
                mesh=mesh,
                input_partition_specs=(spec, spec),
                output_partition_specs=(spec, spec),
            )
            _FP4_OPS[key] = op
        out[name] = op(
            getattr(layer, f"{name}_weight"), getattr(layer, f"{name}_weight_scale_inv")
        )
    layer.w13_weight = torch.nn.Parameter(out["w13"][0], requires_grad=False)
    layer.w13_weight_scale_inv = torch.nn.Parameter(out["w13"][1], requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(out["w2"][0], requires_grad=False)
    layer.w2_weight_scale_inv = torch.nn.Parameter(out["w2"][1], requires_grad=False)
    if layer.w13_weight.device.type == "tpu":
        synchronize_tensors(
            [
                layer.w13_weight,
                layer.w13_weight_scale_inv,
                layer.w2_weight,
                layer.w2_weight_scale_inv,
            ]
        )


def arm_fused_moe_decode(
    model: torch.nn.Module,
    what: str = "model",
    padding_mask: bool = False,
    fp4_experts: bool = False,
) -> int:
    """Arm every eligible MoE layer of `model`; returns how many were armed.
    padding_mask: the layers also mask padded rows themselves
    (FUSED_MOE_DECODE_KERNEL_PADDING_MASK), where _padding_mask_declined allows.
    fp4_experts (q38 FP4D; arm_runner_models passes it for the target model
    only): each armed layer's experts are requantized FP8 -> FP4 e2m1 after
    admission and the VMEM check (_requantize_fp4).

    Collective over the EP group when EP is on: every rank must call it."""
    if not envs.FUSED_MOE_DECODE_KERNEL:
        return 0
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    runners = [m for m in model.modules() if isinstance(m, MoERunner)]
    if not runners:
        return 0
    try:
        mesh = build_ep_mesh()
    except Exception as exc:  # refuse rather than serve a wrong reduction
        logger.warning("Fused MoE decode kernel not armed: no mesh (%s)", exc)
        mesh = None
    n_ranks = mesh.shape[EP_AXIS_NAME] if mesh is not None else 0
    global _RANK_BUFFER, _RANK_BUFFER_START, _RANK_BUFFER_INDEX
    from vllm_torchtpu.layers.adapter.moe_routing import get_experts_start

    max_tokens = envs.FUSED_MOE_DECODE_KERNEL_MAX_TOKENS
    if max_tokens < 1:
        raise ValueError(
            f"FUSED_MOE_DECODE_KERNEL_MAX_TOKENS={max_tokens}: must be >= 1."
        )
    plan = []
    rejected: dict[str, int] = {}
    for runner in runners if mesh is not None else ():
        why: list = []
        admitted = _admit(runner, n_ranks, why)
        if admitted is not None:
            plan.append((runner, *admitted))
        else:
            reason = "; ".join(why)
            rejected[reason] = rejected.get(reason, 0) + 1
            logger.debug(
                "Fused MoE decode kernel: %s not armed: %s",
                getattr(runner, "layer_name", "?"),
                reason,
            )
    for reason, count in rejected.items():
        logger.info(
            "Fused MoE decode kernel declined %d MoE layer(s) of the %s: %s",
            count,
            what,
            reason,
        )
    signature = (
        n_ranks,
        tuple(
            (getattr(r, "layer_name", "?"), ep, shared[4] is not None, scale)
            for r, shared, ep, scale in plan
        ),
    )
    _check_same_arming_on_every_rank(signature, what)
    if padding_mask and plan:
        declined = _padding_mask_declined()
        if declined is not None:
            logger.info(
                "Fused MoE decode kernel: padding mask not taken over for the %s: %s",
                what,
                declined,
            )
            padding_mask = False
    # q38 MFC-AR: once per arming (fail-closed: a set flag that cannot apply raises here, on every rank).
    ar_h8 = _mfcar_config(mesh) if mesh is not None else None
    ar2d = _ar2d_allowed(n_ranks, what) if plan else True
    armed = 0
    fp4_layers = 0
    for runner, shared, expert_parallel, routed_scale in plan:
        layer = runner.routed_experts
        w13_weight = cast(torch.Tensor, layer.w13_weight)
        _check_vmem(max_tokens, layer, shared[2].shape[0], n_ranks)
        if fp4_experts:
            _requantize_fp4(layer, mesh)
            w13_weight = cast(torch.Tensor, layer.w13_weight)
            fp4_layers += 1
        start = get_experts_start(layer) or 0
        if _RANK_BUFFER is None:
            _RANK_BUFFER_INDEX = ep_mesh_index()
            _RANK_BUFFER = torch.tensor(
                [[_RANK_BUFFER_INDEX, start]],
                dtype=torch.int32,
                device=w13_weight.device,
            )
            _RANK_BUFFER_START = start
        elif start != _RANK_BUFFER_START:
            # A collective kernel must arm on every rank or none.
            raise RuntimeError(
                "fused MoE decode kernel: layers on this rank start at different "
                f"experts ({_RANK_BUFFER_START} vs {start})"
            )
        shared_gated = shared[4] is not None
        if not shared_gated:
            # Placeholder for the op's fixed gate operand; the program ignores it.
            shared = (
                *shared[:4],
                torch.zeros(
                    (1, w13_weight.shape[1]),
                    dtype=torch.bfloat16,
                    device=w13_weight.device,
                ),
            )
        setattr(
            runner._quant_method,
            FUSED_MOE_DECODE_OP_ATTR,
            _build_op(
                mesh,
                n_ranks,
                layer.moe_config.experts_per_token,
                expert_parallel,
                max_tokens,
                shared_gated,
                routed_scale,
                padding_mask,
                fp4=fp4_experts,
                # BENLPORT merge: by keyword (his positional ar2d would bind to fp4 here).
                ar2d=ar2d,
                **({} if ar_h8 is None else {"ar_h8": ar_h8}),
            ),
        )
        setattr(runner._quant_method, _PADDING_MASK_ATTR, padding_mask)
        for name, tensor in zip(_SHARED_BUFFERS, shared):
            layer.register_buffer(name, tensor, persistent=False)
        runner._shared_experts = None
        # The op scales the routed experts only; the runner would scale the
        # op's shared + routed sum.
        runner.routed_scaling_factor = 1.0
        runner._forward_entry = runner._select_forward()
        object.__setattr__(runner, _RUNNER_ARMED_ATTR, True)
        object.__setattr__(runner, _PADDING_MASK_ATTR, padding_mask)
        armed += 1
    # Every rank logs: the evidence that all ranks armed the same layers.
    logger.info(
        "Armed the fused MoE decode kernel on %d of %d MoE layers of the %s "
        "(ep_mesh_index %s, experts_start %s, %d ranks, shared gate %s, "
        "routed_scale %s, up to %d tokens; GMM MoE above; padding mask %s)",
        armed,
        len(runners),
        what,
        _RANK_BUFFER_INDEX if armed else None,
        _RANK_BUFFER_START if armed else None,
        n_ranks,
        sorted({s[2] for s in signature[1]}),
        sorted({s[3] for s in signature[1]}),
        max_tokens,
        "in the op" if padding_mask and armed else "outside",
    )
    if fp4_experts:
        logger.info(
            "%s: %d of %d armed MoE layers of the %s requantized FP8 -> FP4 e2m1 "
            "(per-output-channel f32 scales; W4A8 in the kernel; pid %d)",
            FP4_ENGAGED,
            fp4_layers,
            armed,
            what,
            os.getpid(),
        )
    if armed and ar_h8 is not None:
        logger.info(
            "q38 MFC-AR ARMED (%s): VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS=%d: fused MoE decode buckets of at least "
            "%d tokens (%s) emit the kernel's partial and %s reduces it in the same op (wire %s, pairs %s); "
            "smaller buckets keep the in-kernel all-reduce",
            what,
            ar_h8[0],
            ar_h8[0],
            "any row count" if ar_h8[1] == "xla" else f"that H8 takes: a multiple of 16, at most {ar_h8[3]}",
            "an XLA psum" if ar_h8[1] == "xla" else "H8",
            ar_h8[1],
            ar_h8[2],
        )
    return armed


def fused_moe_decode(
    quant_method: Any, layer: Any, x: torch.Tensor, topk_weights, topk_ids
) -> torch.Tensor:
    """Forward for an armed layer: the all-reduced (shared + routed) output.

    One torch op for every token count; above the cap the exported program
    runs the GMM MoE path (with its own all-reduce), so an armed layer always
    returns the reduced sum.
    """
    shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_gate_weight = (
        getattr(layer, name) for name in _SHARED_BUFFERS
    )
    op = getattr(quant_method, FUSED_MOE_DECODE_OP_ATTR)
    rank = _RANK_BUFFER
    if fused_moe_decode_masks_padding(quant_method):
        # The same two ops in every layer, so XLA's CSE leaves one per step.
        count = token_padding.local_valid_count(x.shape[0])
        rank = torch.cat([rank, count.view(1, 1)], dim=1)
    dump = getattr(layer, "_routing_dump", None)
    if dump is not None:
        _write_routing_dump(quant_method, dump, x, topk_ids)
    return op(
        x,
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        shared_gate_weight,
        topk_weights,
        topk_ids,
        rank,
    )


def _write_routing_dump(quant_method, dump, x, topk_ids) -> None:
    """Records the step's valid-row count and routing (VLLM_TPU_MOE_ROUTE_DUMP).

    Row 0 holds the count in every column, rows 1.. the topk_ids; the runner
    saves them on sampled steps (models/vllm/qwen4_exp/routing_dump.py). The
    buffer holds every row a step can have, so topk_ids goes in unsliced: a
    slice to a constant would guard the traced row count."""
    if fused_moe_decode_masks_padding(quant_method) or envs.TPU_MOE_SKIP_PADDED_TOKENS:
        # The op's own count when it masks padding (one op per step after CSE).
        count = token_padding.local_valid_count(x.shape[0])
    else:
        count = torch.zeros(1, dtype=torch.int32, device=x.device) + x.shape[0]
    head = count.to(torch.int32).view(1, 1).expand(1, dump.shape[1])
    update_rows_(dump, torch.cat([head, topk_ids.to(torch.int32)], dim=0))


def arm_runner_models(model_runner: Any) -> int:
    """Arm the target model and, when it is a separate module, the drafter's
    model (the MTP layer). Called once after the drafter has loaded, when every
    module has its final weight layout. The drafter keeps the padded-row masks
    outside the op: its row-evaluated forwards mask by row index, and its
    padding mask is the target step's unless VLLM_TPU_MTP_DRAFT_PADDING_MASK."""
    armed = arm_fused_moe_decode(
        model_runner.model,
        "target model",
        padding_mask=envs.FUSED_MOE_DECODE_KERNEL_PADDING_MASK,
        fp4_experts=fp4_experts_requested(),
    )
    # q38 FP4D: the drafter's experts stay FP8 (no fp4_experts below).
    # Read the attribute, not the runner's `_async_drafter` property: that
    # property asserts a drafter exists, so it raises for runs without
    # speculative decoding instead of returning a default.
    drafter = getattr(model_runner, "drafter", None)
    draft = getattr(drafter, "draft_model", None) or getattr(drafter, "model", None)
    if isinstance(draft, torch.nn.Module) and draft is not model_runner.model:
        armed += arm_fused_moe_decode(draft, "draft model")
    return armed
