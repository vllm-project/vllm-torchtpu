"""TP expert layouts. TPU_MOE_EXPERT_LAYOUT=dual: every rank keeps its EP experts (and the redundant replicas) for
prefill and adds the TP slices of every expert for decode (<= DUAL_MAX_ROWS routed rows, moe_tp_stream v5); under
TPU_MINIMAX_M3_MK_BACKBONE the TP copy is restacked into the mkb_layout tp_* groups (read in place at (stack, layer)).
TPU_MOE_EXPERT_LAYOUT=tp: every rank holds a 1/ep slice of the intermediate dim of
EVERY expert and no EP copy (no redundant experts). Decode steps run the routed experts through
kernels/experimental/moe_tp_stream (row-sparse streamed TP kernel: v3 up to TP_STREAM_V3_MAX_ROWS routed rows, v2
above); each rank's output is its partial sum, the same contract as the EP path, so the layer's all-reduce stays.
Prefill steps go through `prefill` (installed by the TP prefill MoE path); without it a prefill step raises.

Load: the TP slices come from the checkpoint exactly as moe_tp_dense captures them (widened EP weight filter, same
scale fusion and block-128 requantization, so the values equal the EP weights'); w13 is stored in the wide layout
(moe_tp_stream.to_wide), w2 as is. The layer's EP weights are cut to one expert after loading, so the HBM they held
goes to the KV pool (vLLM sizes it after load).
"""

from typing import Any

import jax
import jax.numpy as jnp
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

LAYOUT: str = str(envs.TPU_MOE_EXPERT_LAYOUT or "ep").strip().lower()
if LAYOUT not in ("ep", "tp", "dual"):
    raise ValueError(f"TPU_MOE_EXPERT_LAYOUT={LAYOUT!r}: expected 'ep', 'tp' or 'dual'")
ENABLED: bool = LAYOUT in ("tp", "dual")  # build the TP copy
DUAL: bool = LAYOUT == "dual"  # keep the EP weights (prefill, larger decode steps)
AHEAD: int = int(envs.TPU_MOE_TP_STREAM_AHEAD)
V3_MAX_ROWS: int = int(envs.TPU_MOE_TP_STREAM_V3_MAX_ROWS)
FOLD: bool = bool(envs.TPU_MOE_TP_STREAM_FOLD)
PAIR: bool = bool(envs.TPU_MOE_TP_STREAM_PAIR)
DECODE_MAX_TOKENS: int = 512  # larger steps are prefill (the TP prefill path)
DUAL_MAX_ROWS: int = 512  # dual: decode steps with T * topk <= this run v5 on the TP copy, the rest the EP path
_STATS = {"layers": 0, "bytes": 0, "freed": 0}
prefill = None  # set by the TP prefill MoE module: prefill(layer, x, topk_weights, logical_ids, activation) -> [T, H]


def check_config() -> None:
    if ENABLED and not DUAL and int(envs.VLLM_TPU_MOE_REDUNDANT_EXPERTS or 0):
        raise ValueError("TPU_MOE_EXPERT_LAYOUT=tp holds every expert on every rank: set "
                         "VLLM_TPU_MOE_REDUNDANT_EXPERTS=0")


def active(layer: Any) -> bool:
    if hasattr(layer, "_tpo_w1"):
        return True
    from vllm_torchtpu.layers.adapter import mkb_layout

    return mkb_layout.tp_row(layer) is not None


def handles(layer: Any, num_tokens: int, topk: int) -> bool:
    """This layer's step runs on the TP copy (tp: always; dual: decode steps up to DUAL_MAX_ROWS routed rows)."""
    if not active(layer):
        return False
    return not DUAL or num_tokens * topk <= DUAL_MAX_ROWS


def operands(layer: Any):
    """(w1w, s1w, w2, s2, layer operand or None): the layer's own buffers, or the [L, ...] stacks and its row."""
    from vllm_torchtpu.layers.adapter import mkb_layout

    if mkb_layout.tp_row(layer) is None:
        return layer._tpo_w1, layer._tpo_s1, layer._tpo_w2, layer._tpo_s2, None
    return (*mkb_layout.tp_operands(layer), mkb_layout.layer_operand(layer))


def build(layer: Any, w13: torch.Tensor, s13k: torch.Tensor, w2: torch.Tensor, s2k: torch.Tensor, fs: int,
          activation: str | None = None) -> None:
    """From moe_tp_dense.finalize under TPU_MOE_EXPERT_LAYOUT=tp: the requantized TP slices (w13 [E, H, 2Fs] fp4,
    s13k [E, H/128, 1, 2Fs], w2 [E, Fs, H], s2k [E, Fs/128, 1, H]) -> wide w13 buffers + w2 buffers; free the EP
    weights."""
    w1w, s1w = _wide_op()(w13, s13k)
    for name, t in (("_tpo_w1", w1w), ("_tpo_s1", s1w), ("_tpo_w2", w2), ("_tpo_s2", s2k)):
        layer.register_buffer(name, t, persistent=False)
    layer._tpo_fs = int(fs)
    nbytes = sum(int(t.numel()) * t.element_size() for t in (w1w, s1w, w2, s2k))
    freed = 0 if DUAL else _free_ep(layer)
    if activation is not None:  # Dynamo cannot build a jax_op inside a traced forward
        _get_op(activation)
        if DUAL:
            _get_op(activation, stacked=True)
    _STATS["layers"] += 1
    _STATS["bytes"] += nbytes
    _STATS["freed"] += freed
    if _STATS["layers"] == 1 or _STATS["layers"] % 19 == 0:
        logger.warning("[moe-tp-only] TPU_MOE_EXPERT_LAYOUT=%s: %d layers, TP w1w %s s1w %s w2 %s s2 %s, %d bytes "
                       "(%.2f GiB) held, %d EP bytes (%.2f GiB) freed so far",
                       LAYOUT, _STATS["layers"], list(w1w.shape), list(s1w.shape), list(w2.shape), list(s2k.shape),
                       _STATS["bytes"], _STATS["bytes"] / 2**30, _STATS["freed"], _STATS["freed"] / 2**30)


def _free_ep(layer: Any) -> int:
    """Cut the EP expert weights to their first expert (keeps rank and dtypes for code that inspects them)."""
    freed = 0
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        p = getattr(layer, name, None)
        if p is None or p.data.dim() == 0 or p.data.shape[0] <= 1:
            continue
        freed += int(p.data.numel()) * p.data.element_size() * (p.data.shape[0] - 1) // p.data.shape[0]
        p.data = p.data[:1].clone()
    return freed


_WIDE_OP = None


def _wide_jax(w13: jax.Array, s13: jax.Array) -> tuple[jax.Array, jax.Array]:
    from vllm_torchtpu.kernels.experimental.moe_tp_stream import to_wide

    return to_wide(w13, s13)


def _wide_op():
    global _WIDE_OP
    if _WIDE_OP is None:
        from torch_tpu._internal import pallas

        _WIDE_OP = pallas.jax_op("pallas::moe_tp_only_wide", _wide_jax)
    return _WIDE_OP


# --------------------------------------------------------------------------- traced (decode)


def _entries_small(sizes, mcap, max_ent):
    """moe_tp_stream.entries for calls where no group needs more than 2 pieces (decode: rows per group <= T <=
    mcap); a few small XLA ops, no repeat."""
    from vllm_torchtpu.kernels.experimental.moe_tp_stream import _SUB

    g = sizes.shape[0]
    off = jnp.cumsum(sizes) - sizes
    first = jnp.minimum(mcap - off % _SUB, sizes)
    grp = jnp.repeat(jnp.arange(g, dtype=jnp.int32)[:, None], 2, axis=1).reshape(-1)
    cur = jnp.stack([off, off + first], axis=1).reshape(-1)
    rows = jnp.stack([first, sizes - first], axis=1).reshape(-1)
    valid = jnp.stack([sizes > 0, sizes > first], axis=1).reshape(-1)
    idx = jnp.where(valid, jnp.cumsum(valid) - 1, max_ent)
    num = jnp.sum(valid).astype(jnp.int32).reshape(1)
    z = jnp.zeros((max_ent,), jnp.int32)
    ent = jnp.concatenate([z.at[idx].set(grp, mode="drop"), z.at[idx].set(cur, mode="drop"),
                           z.at[idx].set(rows, mode="drop")])
    return ent, num


def decode_jax(x, topk_weights, logical_ids, w1w, s1w, w2, s2, *, activation, ahead=AHEAD, v3_max_rows=V3_MAX_ROWS,
               interpret=False, fold=None, pair=None):
    """One rank's routed-expert partial [T, H] for a decode step over the TP-only layout."""
    from vllm_torchtpu.kernels.experimental import moe_tp_stream as tps

    t, h = x.shape
    topk = logical_ids.shape[-1]
    e = w1w.shape[0]
    r = t * topk
    if (FOLD if fold is None else fold) and r <= v3_max_rows:
        # v5: route prep, permute, the pipelined TP stream and the combine in one kernel
        return tps.tp_stream_v5(x, logical_ids, topk_weights, w1w, s1w, w2, s2, fuse_act=activation, ahead=ahead,
                                interpret=interpret, pair=PAIR if pair is None else pair)
    rp = -(-r // 16) * 16
    ids = logical_ids.reshape(-1).astype(jnp.int32)
    onehot = (ids[:, None] == jnp.arange(e, dtype=jnp.int32)[None, :]).astype(jnp.int32)  # [R, E]
    sizes = jnp.sum(onehot, axis=0)
    off = jnp.cumsum(sizes) - sizes
    within = jnp.sum((jnp.cumsum(onehot, axis=0) - onehot) * onehot, axis=1)
    pos = off[ids] + within  # sorted row of route i (stable by expert)
    rows_iota = jnp.arange(rp, dtype=jnp.int32)
    perm = (pos[None, :] == rows_iota[:, None]).astype(x.dtype)  # [Rp, R] one-hot
    x_sorted = jnp.dot(perm, jnp.repeat(x, topk, axis=0), preferred_element_type=jnp.float32).astype(x.dtype)
    mcap, max_ent = tps.v2_geometry(rp, e, max_group_size=t)
    ent = _entries_small(sizes, mcap, max_ent) if t <= mcap else tps.entries(sizes, mcap, max_ent)
    if rp <= v3_max_rows:
        y = tps.tp_stream_v3(x_sorted, w1w, w2, sizes, s1w, s2, fuse_act=activation, out_dtype=x.dtype, ahead=ahead,
                             max_group_size=t, ent=ent, interpret=interpret)
    else:
        y = tps.tp_stream_v2(x_sorted, w1w, w2, sizes, s1w, s2, fuse_act=activation, out_dtype=x.dtype,
                             ahead=min(ahead, 2), max_group_size=t, ent=ent, interpret=interpret)
    # combine: out[t] = sum_k w[t, k] * y[pos[t, k]] (the EP one-hot combine's form: bf16 weights, f32 sums)
    comb = (pos.reshape(t, topk)[:, :, None] == rows_iota[None, None, :]).astype(x.dtype) * \
        topk_weights.astype(x.dtype)[:, :, None]
    return jnp.dot(jnp.sum(comb, axis=1), y, preferred_element_type=jnp.float32).astype(x.dtype)


_OPS: dict = {}


def _get_op(activation: str, stacked: bool = False):
    op = _OPS.get((activation, stacked))
    if op is not None:
        return op
    from torch_tpu._internal import pallas

    if stacked:
        def body(x: jax.Array, topk_weights: jax.Array, logical_ids: jax.Array, w1w: jax.Array, s1w: jax.Array, w2: jax.Array, s2: jax.Array,
                 layer: jax.Array) -> jax.Array:
            # [L, E, ...] stacks read in place at .at[layer, e] (v5 only: dual decode steps <= DUAL_MAX_ROWS)
            from vllm_torchtpu.kernels.experimental import moe_tp_stream as tps

            return tps.tp_stream_v5(x, logical_ids, topk_weights, w1w, s1w, w2, s2, fuse_act=activation,
                                    ahead=AHEAD, pair=PAIR, layer=layer)
    else:
        def body(x: jax.Array, topk_weights: jax.Array, logical_ids: jax.Array, w1w: jax.Array, s1w: jax.Array, w2: jax.Array, s2: jax.Array) -> jax.Array:
            return decode_jax(x, topk_weights, logical_ids, w1w, s1w, w2, s2, activation=activation)

    op = pallas.jax_op(f"pallas::moe_tp_only_decode_{len(_OPS)}", body)
    op.register_fake(lambda x, *a: torch.empty_like(x))
    _OPS[(activation, stacked)] = op
    return op


def fused_moe(layer: Any, x: torch.Tensor, topk_weights: torch.Tensor, logical_ids: torch.Tensor,
              activation: str) -> torch.Tensor:
    """Torch side, from nvfp4 apply: decode steps (T <= DECODE_MAX_TOKENS) on the TP stream kernels, prefill steps on
    the installed TP prefill path."""
    if x.shape[0] <= DECODE_MAX_TOKENS:
        logger.info_once("[moe-tp-only] decode MoE on moe_tp_stream (v3 <= %d routed rows, ahead %d)", V3_MAX_ROWS,
                         AHEAD)
        w1w, s1w, w2, s2, lyr = operands(layer)
        ids = logical_ids.to(torch.int32)
        if lyr is not None:
            return _get_op(activation, stacked=True)(x, topk_weights, ids, w1w, s1w, w2, s2, lyr)
        return _get_op(activation)(x, topk_weights, ids, w1w, s1w, w2, s2)
    if prefill is None:
        raise NotImplementedError("TPU_MOE_EXPERT_LAYOUT=tp: no TP prefill MoE path installed "
                                  "(moe_tp_only.prefill)")
    return prefill(layer, x, topk_weights, logical_ids, activation)
