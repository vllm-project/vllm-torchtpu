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
"""TP-sliced decode experts beside the EP layout (NVFP4 MoE layers).

``TPU_MOE_TP_DENSE_FP4_MAX_TOKENS=<n>`` (default 0 = off). Under EP a decode
step's routed experts cost the busiest rank's distinct experts, with whole
experts as the balance unit. With this on, every rank also holds a 1/ep slice
of the intermediate dim of EVERY expert (gate slice | up slice of w13, the
matching rows of w2), and steps of up to ``n`` tokens run all their routed
experts on every rank through ``kernels/experimental/moe_tp_dense_fp4``: each
rank streams 1/ep of every hit expert, so the weight reads are balanced by
construction. Each rank's output is a partial sum over its slice, the same
contract as the EP path's partial sum over its experts, so the layer's existing
all-reduce stays. Prefill (more than ``n`` tokens) keeps the EP path.

The slices come straight from the checkpoint: the EP weight filter is widened
(as redundant experts do), each expert parameter's loader also copies this
rank's rows of every expert into raw buffers, and after loading the raw slices
go through the same scale fusion and block requantization as the EP weights.
Slices align with the 128-row requant blocks, so the TP copy holds exactly the
EP weights' values.

The decision between the two paths is static (token count of the traced
bucket) and made inside one custom op that takes both weight sets, so every
bucket's graph has the same inputs.

``TPU_MOE_TP_DENSE_FP4_LAYERS=<start>:<end>`` (end exclusive) keeps the copy to
the backbone's decoder layers in that range: the copy costs a 1/ep slice of
every expert per layer and rank, so a range spends less KV memory on it. The
other layers take no copy and keep the EP path at every step; everything that
reads the copy (nvfp4 apply, Kernel A, qkvn) already decides per layer by
``active``.
"""

import re
from typing import Any

import jax
import jax.numpy as jnp
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

MAX_TOKENS: int = int(envs.TPU_MOE_TP_DENSE_FP4_MAX_TOKENS)
ENABLED: bool = MAX_TOKENS > 0
BD2: bool = bool(envs.TPU_MOE_TP_DENSE_FP4_BD2)
FUSED_PROLOGUE: bool = bool(envs.TPU_MOE_TP_DENSE_FUSED_PROLOGUE)
QB = 128
ROW_ALIGN = 8

_RAW = ("w13_weight", "w13_weight_scale", "w13_weight_scale_2",
        "w2_weight", "w2_weight_scale", "w2_weight_scale_2")
_STATS = {"layers": 0, "bytes": 0}
# TPU_MOE_TP_DENSE_STACK_NATIVE: the copy is written into rows of the mkb_layout ka_tw / ka_ts stacks (row = the
# layer's place in prepare order, i.e. layer order over the layers that took the copy); no per-layer buffers.
STACK_NATIVE: bool = bool(envs.TPU_MOE_TP_DENSE_STACK_NATIVE)
_NATIVE: dict = {"layers": []}


def parse_layers(spec: str) -> tuple[int, int] | None:
    """TPU_MOE_TP_DENSE_FP4_LAYERS: "<start>:<end>" -> (start, end), end
    exclusive; "" -> None (every layer)."""
    spec = (spec or "").strip()
    if not spec:
        return None
    m = re.fullmatch(r"(\d+):(\d+)", spec)
    if m is None or int(m.group(1)) >= int(m.group(2)):
        raise ValueError(f"TPU_MOE_TP_DENSE_FP4_LAYERS={spec!r}: expected '<start>:<end>' "
                         "with start < end (decoder layer indices, end exclusive)")
    return int(m.group(1)), int(m.group(2))


LAYERS: tuple[int, int] | None = parse_layers(envs.TPU_MOE_TP_DENSE_FP4_LAYERS)
_LAYER_INDEX = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def layer_index(layer: Any) -> int | None:
    """Decoder layer index from the layer's name ("model.layers.<i>.…"), or None."""
    m = _LAYER_INDEX.search(str(getattr(layer, "layer_name", "") or ""))
    return int(m.group(1)) if m else None


def in_layer_range(layer: Any) -> bool:
    """Whether TPU_MOE_TP_DENSE_FP4_LAYERS lets this layer take the copy."""
    if LAYERS is None:
        return True
    idx = layer_index(layer)
    return idx is not None and LAYERS[0] <= idx < LAYERS[1]


def prepare(layer: Any, hidden_size: int, intermediate_size: int) -> None:
    """From create_weights: decide whether this layer gets a TP copy (or, TPU_MOE_EXPERT_LAYOUT=tp, its only
    expert weights)."""
    from vllm_torchtpu.layers.adapter import moe_tp_only

    tp_only = moe_tp_only.ENABLED
    if not ENABLED and not tp_only:
        return
    moe_tp_only.check_config()
    from vllm_torchtpu.layers.adapter import moe_redundant

    use_ep, ep, rank = moe_redundant._layer_ep(layer)
    reason = None
    if not use_ep or ep < 2:
        reason = "expert parallelism is off"
    elif intermediate_size % (ep * QB):
        reason = f"intermediate {intermediate_size} does not split into {ep} x {QB}-row blocks"
    elif hidden_size % QB:
        reason = f"hidden {hidden_size} is not a multiple of {QB}"
    elif moe_redundant._model_tag() != "backbone":
        reason = f"graph {moe_redundant._model_tag()!r} is traced once for every bucket"
    if reason is not None:
        logger.warning_once("[moe-tp-dense] TPU_MOE_TP_DENSE_FP4_MAX_TOKENS ignored: %s.", reason)
        return
    if not tp_only and not in_layer_range(layer):
        logger.info_once("[moe-tp-dense] TPU_MOE_TP_DENSE_FP4_LAYERS=%d:%d: layers outside the range keep "
                         "the EP path (first: %s)", LAYERS[0], LAYERS[1], getattr(layer, "layer_name", "?"))
        return
    native = STACK_NATIVE
    if native:
        _native_refusals()
    moe_redundant._widen_ep_weight_filter()
    layer._tpd = {
        "ep": ep,
        "rank": rank,
        "E": int(layer.global_num_experts),
        "H": int(hidden_size),
        "I": int(intermediate_size),
        "raw": {},
        "seen": {n: set() for n in _RAW},
    }
    if native:
        layer._tpd.update(native=True, row=len(_NATIVE["layers"]))
        _NATIVE["layers"].append(layer)


def _native_refusals() -> None:
    """TPU_MOE_TP_DENSE_STACK_NATIVE against the readers it does not cover (they take per-layer tensors)."""
    from vllm_torchtpu.layers.adapter import moe_tp_only

    bad = []
    if moe_tp_only.ENABLED or moe_tp_only.DUAL:
        bad.append(f"TPU_MOE_EXPERT_LAYOUT={moe_tp_only.LAYOUT} (the dual / TP-only copies are not stack-native)")
    if envs.TPU_MINIMAX_M3_SHARED_IN_COMBINE:
        bad.append("TPU_MINIMAX_M3_SHARED_IN_COMBINE (its per-layer op takes the TP-dense copy without a layer row)")
    if bad:
        raise NotImplementedError("TPU_MOE_TP_DENSE_STACK_NATIVE: " + "; ".join(bad))


def native_layers() -> list:
    """The layers whose copy lives in the stack-native ka_tw / ka_ts rows, in row order."""
    return list(_NATIVE["layers"])


def reset_native() -> None:
    """Tests: forget the stack-native registry."""
    _NATIVE["layers"].clear()


def _raw_buffer(st: dict, name: str, shape: tuple, dtype, device) -> torch.Tensor:
    buf = st["raw"].get(name)
    if buf is None:
        buf = torch.zeros(shape, dtype=dtype, device=device)
        st["raw"][name] = buf
    return buf


def _capture(st: dict, pname: str, param: torch.Tensor, lw: torch.Tensor,
             shard_id: str, eid: int) -> None:
    """Copy this rank's TP rows of checkpoint tensor `lw` (one expert, one shard)."""
    ep, c, E, I = st["ep"], st["rank"], st["E"], st["I"]
    if not 0 <= eid < E:
        return
    i_s = I // ep
    dev = torch.device("cpu")
    if pname in ("w13_weight", "w13_weight_scale"):
        if shard_id not in ("w1", "w3"):
            return
        # lw [I, H / pack] (packed weight) or [I, H / group] (block scale).
        rows = lw[c * i_s:(c + 1) * i_s]
        buf = _raw_buffer(st, pname, (E, 2 * i_s, lw.shape[-1]), lw.dtype, dev)
        off = 0 if shard_id == "w1" else i_s
        buf[eid, off:off + i_s].copy_(rows.to(dev))
        st["seen"][pname].add((eid, shard_id))
    elif pname in ("w2_weight", "w2_weight_scale"):
        if shard_id != "w2":
            return
        # lw [H, I / pack] or [H, I / group]: contracting dim last.
        per = lw.shape[-1] // ep
        cols = lw[:, c * per:(c + 1) * per]
        buf = _raw_buffer(st, pname, (E, lw.shape[0], per), lw.dtype, dev)
        buf[eid].copy_(cols.to(dev))
        st["seen"][pname].add((eid, shard_id))
    elif pname == "w13_weight_scale_2":
        if shard_id not in ("w1", "w3"):
            return
        buf = _raw_buffer(st, pname, (E, 2), torch.float32, dev)
        buf[eid, 0 if shard_id == "w1" else 1].copy_(lw.reshape(-1)[0].to(torch.float32).to(dev))
        st["seen"][pname].add((eid, shard_id))
    elif pname == "w2_weight_scale_2":
        if shard_id != "w2":
            return
        buf = _raw_buffer(st, pname, (E,), torch.float32, dev)
        buf[eid].copy_(lw.reshape(-1)[0].to(torch.float32).to(dev))
        st["seen"][pname].add((eid, shard_id))
    want = 2 * E if pname.startswith("w13") else E
    if len(st["seen"][pname]) == want and pname in st["raw"] and st["raw"][pname].device.type == "cpu" and \
            not st.get("native"):
        # One host-to-device copy per tensor once every expert's slice is in. Stack-native: the slices stay on the
        # host until this layer's finalize (the device holds the stack plus one layer's slices, never all of them).
        st["raw"][pname] = st["raw"][pname].to(param.device)


def wrap_weight_loaders(layer: Any) -> None:
    """From create_weights, after any other wrapper: also capture TP slices."""
    st = getattr(layer, "_tpd", None)
    if st is None:
        return
    for pname, param in list(layer.named_parameters(recurse=False)):
        if pname not in _RAW:
            continue
        orig = getattr(param, "weight_loader", None)
        if orig is None or getattr(orig, "_tpd_wrapped", False):
            continue

        def loader(param, loaded_weight, weight_name, shard_id, expert_id,
                   return_success=False, _orig=orig, _pname=pname):
            _capture(st, _pname, param, loaded_weight, shard_id, int(expert_id))
            return _orig(param, loaded_weight, weight_name, shard_id, expert_id,
                         return_success=return_success)

        loader._tpd_wrapped = True
        param.weight_loader = loader


def align_global_scales(layer: Any) -> None:
    """From process_weights_after_loading, BEFORE the EP scales are fused: the
    raw slices hold the checkpoint's per-tensor scales, while a model's quant
    method may have transformed its own copies (MiniMax M3's compressed-tensors
    checkpoint stores reciprocals and inverts them first). Compare against this
    rank's native experts and apply the same transform."""
    st = getattr(layer, "_tpd", None)
    if st is None or _dummy_weights():
        return
    ep, rank, E = st["ep"], st["rank"], st["E"]
    native = E // ep
    for name in ("w13_weight_scale_2", "w2_weight_scale_2"):
        raw = st["raw"].get(name)
        if raw is None:
            continue
        mine = getattr(layer, name).data[:native].to(torch.float32).reshape(native, -1)
        ref = raw[rank * native:(rank + 1) * native].to(mine.device).reshape(native, -1)
        if torch.allclose(mine, ref, rtol=1e-5, atol=0):
            continue
        if torch.allclose(mine * ref, torch.ones_like(mine), rtol=1e-5, atol=0):
            st["raw"][name] = torch.reciprocal(raw)
            logger.info_once("[moe-tp-dense] per-tensor scales inverted like the layer's (%s)", name)
            continue
        raise RuntimeError(f"[moe-tp-dense] {name}: captured scales match neither the layer's nor their reciprocal")


def _dummy_weights() -> bool:
    from vllm_torchtpu.layers.adapter import moe_redundant

    return moe_redundant._dummy_weights()


def finalize(layer: Any, ep_w13_scale: torch.Tensor, activation: str) -> None:
    """From process_weights_after_loading, after the EP weights are prepared:
    fuse + requantize the raw TP slices exactly like the EP weights, register
    them as buffers and free the raw slices."""
    st = getattr(layer, "_tpd", None)
    if st is None:
        return
    from vllm_torchtpu.layers.adapter.fused_moe import requant_load_kmajor_fp4

    ep, E, H, I = st["ep"], st["E"], st["H"], st["I"]
    i_s = I // ep
    block = H // int(ep_w13_scale.shape[1])
    if block != QB:
        logger.warning_once("[moe-tp-dense] off: EP weight block %d != %d", block, QB)
        layer._tpd = None
        return
    raw = st["raw"]
    want = {"w13_weight": 2 * E, "w13_weight_scale": 2 * E, "w13_weight_scale_2": 2 * E,
            "w2_weight": E, "w2_weight_scale": E, "w2_weight_scale_2": E}
    missing = {n: want[n] - len(st["seen"][n]) for n in _RAW if len(st["seen"][n]) != want[n]}
    if missing and not _dummy_weights():
        raise RuntimeError(f"[moe-tp-dense] {layer.layer_name}: slices never loaded {missing} "
                           "(is the EP weight filter still on?)")
    dev = layer.w13_weight.device
    if st.get("native"):
        for name in list(raw):  # this layer's host slices to the device, now (stack-native)
            raw[name] = raw[name].to(dev)
    if missing:  # dummy weights: shapes only.
        g = 16
        raw.setdefault("w13_weight", torch.zeros((E, 2 * i_s, H // 2), dtype=torch.uint8, device=dev))
        raw.setdefault("w13_weight_scale", torch.ones((E, 2 * i_s, H // g), dtype=torch.float32, device=dev))
        raw.setdefault("w13_weight_scale_2", torch.ones((E, 2), dtype=torch.float32, device=dev))
        raw.setdefault("w2_weight", torch.zeros((E, H, i_s // 2), dtype=torch.uint8, device=dev))
        raw.setdefault("w2_weight_scale", torch.ones((E, H, i_s // g), dtype=torch.float32, device=dev))
        raw.setdefault("w2_weight_scale_2", torch.ones((E,), dtype=torch.float32, device=dev))
    s13 = raw.pop("w13_weight_scale").to(torch.float32)
    g13 = raw.pop("w13_weight_scale_2")
    s13 = torch.cat([s13[:, :i_s] * g13[:, 0].view(-1, 1, 1),
                     s13[:, i_s:] * g13[:, 1].view(-1, 1, 1)], dim=1)
    s2 = raw.pop("w2_weight_scale").to(torch.float32) * raw.pop("w2_weight_scale_2").view(-1, 1, 1)
    w13, s13k = requant_load_kmajor_fp4(raw.pop("w13_weight"), s13, QB)
    del s13
    w2, s2k = requant_load_kmajor_fp4(raw.pop("w2_weight"), s2, QB)
    del s2
    from vllm_torchtpu.layers.adapter import moe_tp_only

    if moe_tp_only.ENABLED:  # TP-only layout: wide w13 + w2 buffers, the EP weights freed
        moe_tp_only.build(layer, w13, s13k, w2, s2k, int(i_s), activation)
        if not dual_ka(layer):
            layer._tpd = None
            return
        # dual + TPU_MOE_TP_DENSE_FP4_MAX_TOKENS: also the packed Kernel A copy below (same slices)
    w, s = _pack_op()(w13, s13k, w2, s2k)
    packed_shapes = [list(w.shape), list(s.shape)]
    shapes = [list(w13.shape), list(s13k.shape), list(w2.shape), list(s2k.shape)]
    del w13, s13k, w2, s2k
    native = bool(st.get("native"))
    if native:
        _native_store(layer, st, w, s)
    else:
        layer.register_buffer("_tpd_w", w, persistent=False)
        layer.register_buffer("_tpd_s", s, persistent=False)
    # Traced code reads only the buffers and plain ints, never the load-time state.
    layer._tpd = None
    layer._tpd_fs = int(i_s)
    nbytes = sum(int(t.numel()) * t.element_size() for t in (w, s))
    if native:
        del w, s
        if dev.type == "tpu":
            from vllm_torchtpu.layers.adapter import mkb_layout

            # run this layer's put now, so its packed copy and slices are freed before the next layer's
            mkb_layout._release_device_memory(dev, mkb_layout.stack(mkb_layout.KA_GROUPS[0]))
    _STATS["layers"] += 1
    _STATS["bytes"] += nbytes
    if dev.type == "tpu":
        # Build the op outside tracing, with the exact key forward uses.
        get_op(topk=layer.moe_config.experts_per_token, fs=int(i_s), activation=activation,
               stacked="ka" if native else False)
    if _STATS["layers"] == 1:
        logger.info(
            "[moe-tp-dense] TPU_MOE_TP_DENSE_FP4_MAX_TOKENS=%d on: E=%d ep=%d rank=%d "
            "slice I/ep=%d w13/s13/w2/s2=%s packed w=%s s=%s bytes/layer=%d row_align=%d first_layer=%s "
            "TPU_MOE_TP_DENSE_FP4_BD2=%s TPU_MOE_TP_DENSE_FUSED_PROLOGUE=%s TPU_MOE_TP_DENSE_FP4_LAYERS=%s",
            MAX_TOKENS, E, ep, st["rank"], i_s, shapes, packed_shapes[0], packed_shapes[1], nbytes,
            ROW_ALIGN, getattr(layer, "layer_name", "?"), BD2, FUSED_PROLOGUE,
            "%d:%d" % LAYERS if LAYERS else "all")
    if LAYERS is not None:
        logger.info("[moe-tp-dense] copy built on %d layers (%s), %d bytes total",
                    _STATS["layers"], getattr(layer, "layer_name", "?"), _STATS["bytes"])
    if native and st["row"] == len(_NATIVE["layers"]) - 1:
        logger.info("[moe-tp-dense] TPU_MOE_TP_DENSE_STACK_NATIVE: %d layers in the ka_tw / ka_ts stacks, %d bytes",
                    len(_NATIVE["layers"]), _STATS["bytes"])


def _native_store(layer: Any, st: dict, w: torch.Tensor, s: torch.Tensor) -> None:
    """Writes the layer's packed copy into its row of the ka_tw / ka_ts stacks (the first layer allocates them, one
    row per prepared layer) and gives the layer that row (mkb_layout.native_put)."""
    from vllm_torchtpu.layers.adapter import mkb_layout

    rows = len(_NATIVE["layers"])
    for g, t in zip(mkb_layout.KA_GROUPS, (w, s)):
        if not mkb_layout.has(g):
            mkb_layout.native_alloc(g, rows, tuple(t.shape), t.dtype, t.device)
        mkb_layout.native_put(g, layer, t, int(st["row"]))


def dual_ka(layer: Any) -> bool:
    """TPU_MOE_EXPERT_LAYOUT=dual with TPU_MOE_TP_DENSE_FP4_MAX_TOKENS > 0: a layer in TPU_MOE_TP_DENSE_FP4_LAYERS
    gets the packed TP-dense copy (Kernel A, the MKB MODE=full plan) next to the dual layout's wide TP copy (moe_tp_only
    v5): both from the same requantized slices, so they hold the same values (the extra HBM is the packed copy).
    Before this both flags together built only the wide copy (TP_DENSE silently off)."""
    from vllm_torchtpu.layers.adapter import moe_tp_only

    return ENABLED and moe_tp_only.DUAL and in_layer_range(layer)


_PACK_OP = None


def _pack_jax(w13: jax.Array, s13: jax.Array, w2: jax.Array, s2: jax.Array) -> tuple[jax.Array, jax.Array]:
    from vllm_torchtpu.kernels.experimental.moe_tp_dense_fp4 import pack

    return pack(w13, s13.reshape(s13.shape[0], s13.shape[1], -1), w2,
                s2.reshape(s2.shape[0], s2.shape[1], -1))


def _pack_op():
    global _PACK_OP
    if _PACK_OP is None:
        from torch_tpu._internal import pallas

        _PACK_OP = pallas.jax_op("pallas::moe_tp_dense_pack", _pack_jax)
    return _PACK_OP


def active(layer: Any) -> bool:
    """Whether the layer carries the TP-dense copy: its own buffers, or rows of the [L, ...] stacks
    (TPU_MINIMAX_M3_MK_BACKBONE, mkb_layout)."""
    from vllm_torchtpu.layers.adapter import mkb_layout

    return hasattr(layer, "_tpd_w") or mkb_layout.ka_row(layer) is not None


def operands(layer: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """(packed weights, scales) of the TP-dense copy: the layer's buffers, or the [L, ...] stacks (read at the
    layer row the stacked ops take)."""
    from vllm_torchtpu.layers.adapter import mkb_layout

    if mkb_layout.ka_row(layer) is None:
        return layer._tpd_w, layer._tpd_s
    return mkb_layout.stack(mkb_layout.KA_GROUPS[0]), mkb_layout.stack(mkb_layout.KA_GROUPS[1])


# --------------------------------------------------------------------------- traced


def tp_dense_routed(x, topk_weights, topk_ids, w, s, *, fs, act="silu", layer=None):
    """Routed experts of one rank's TP slice for all T tokens (jax). x [T, H];
    topk_* [T, k] with LOGICAL ids; w, s the packed per-expert records
    (moe_tp_dense_fp4.pack). Returns this rank's partial [T, H]."""
    from vllm_torchtpu.kernels.experimental.moe_tp_dense_fp4 import routed_experts

    return routed_experts(x, topk_weights, topk_ids, w, s, fs=fs, act=act, bd2=BD2,
                          fused_prologue=FUSED_PROLOGUE, row_align=ROW_ALIGN,
                          **({} if layer is None else {"layer": layer.reshape(-1)[0]}))


def _op_body(hidden_states: jax.Array, w1: jax.Array, w2: jax.Array, w1_scale: jax.Array,
             w2_scale: jax.Array, topk_weights: jax.Array, topk_ids: jax.Array,
             experts_start: jax.Array, logical_ids: jax.Array, tw: jax.Array,
             ts: jax.Array, topk: int, activation: str, fs: int) -> jax.Array:
    return _op_impl(hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids,
                    experts_start, logical_ids, tw, ts, topk, activation, fs)


def _op_impl(hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids,
             experts_start, logical_ids, tw, ts, topk, activation, fs, layer=None, tp_layer=None):
    from vllm_torchtpu.layers.core.fused_moe_gmm import (
        fused_moe_func,
        resolve_onehot_permute_threshold,
    )

    if 0 < hidden_states.shape[0] <= MAX_TOKENS and activation in ("silu", "swigluoai"):
        logger.info_once("[moe-tp-dense] TP-dense fp4 decode MoE selected (T<=%d, %s)", MAX_TOKENS, activation)
        return tp_dense_routed(hidden_states, topk_weights, logical_ids, tw, ts, fs=fs, act=activation,
                               layer=layer if tp_layer is None else tp_layer)
    return fused_moe_func(
        hidden_states, w1, w2, w1_scale, w2_scale, None, None, topk_weights, topk_ids,
        experts_start, topk=topk, activation=activation, use_ep=True,
        use_sparse_core=envs.USE_MOE_SPARSE_CORE,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(),
        rhs_quant_dtype=None, skip_padded_tokens=envs.TPU_MOE_SKIP_PADDED_TOKENS, layer=layer)


def _op_body_stacked(hidden_states: jax.Array, w1: jax.Array, w2: jax.Array, w1_scale: jax.Array,
                     w2_scale: jax.Array, topk_weights: jax.Array, topk_ids: jax.Array,
                     experts_start: jax.Array, logical_ids: jax.Array, tw: jax.Array,
                     ts: jax.Array, layer: jax.Array, topk: int, activation: str, fs: int) -> jax.Array:
    """`_op_body` with the EP experts as [L, ...] stacks plus the layer row
    (TPU_MINIMAX_M3_MK_BACKBONE)."""
    return _op_impl(hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids,
                    experts_start, logical_ids, tw, ts, topk, activation, fs, layer=layer)


def _op_body_ka(hidden_states: jax.Array, w1: jax.Array, w2: jax.Array, w1_scale: jax.Array,
                w2_scale: jax.Array, topk_weights: jax.Array, topk_ids: jax.Array,
                experts_start: jax.Array, logical_ids: jax.Array, tw: jax.Array,
                ts: jax.Array, layer: jax.Array, topk: int, activation: str, fs: int) -> jax.Array:
    """`_op_body` with the EP experts per layer and the TP-dense copy as the stack-native [L, ...] stacks plus the
    layer's row (TPU_MOE_TP_DENSE_STACK_NATIVE without the restacked EP experts)."""
    return _op_impl(hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids,
                    experts_start, logical_ids, tw, ts, topk, activation, fs, tp_layer=layer)


_OPS: dict = {}


def get_op(*, topk: int, fs: int, activation: str = "silu", stacked: bool | str = False):
    """stacked: False (per-layer tensors), True (EP experts and TP-dense copy as stacks, one layer row) or "ka" (EP
    per layer, the TP-dense copy as the stack-native stacks read at the row)."""
    key = (topk, activation, fs) + ({True: ("stacked",), "ka": ("ka_stacked",)}.get(stacked, ()))
    op = _OPS.get(key)
    if op is not None:
        return op
    from torch_tpu._internal import pallas

    # Statics go in as trailing call arguments (as moe_redundant's assign op).
    if stacked:
        op = pallas.jax_op(f"pallas::fused_moe_tp_dense_{len(_OPS)}",
                           _op_body_ka if stacked == "ka" else _op_body_stacked)
        op.register_fake(
            lambda hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids,
            experts_start, logical_ids, tw, ts, layer, topk, activation, fs: torch.empty_like(hidden_states)
        )
    else:
        op = pallas.jax_op(f"pallas::fused_moe_tp_dense_{len(_OPS)}", _op_body)
        op.register_fake(
            lambda hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids,
            experts_start, logical_ids, tw, ts, topk, activation, fs: torch.empty_like(hidden_states)
        )
    _OPS[key] = op
    return op


def fused_moe(layer: Any, kwargs: dict, logical_ids: torch.Tensor,
              mkb_layer: torch.Tensor | None = None) -> torch.Tensor:
    """Torch side: the EP fused-MoE call of nvfp4 apply, plus the TP copy.
    ``mkb_layer``: the EP kwargs hold [L, ...] stacks, read at this row."""
    from vllm_torchtpu.layers.adapter import mkb_layout

    # the EP experts per layer with the stack-native TP-dense copy: the "ka" op, the layer row read by tw / ts only
    ka = mkb_layer is None and mkb_layout.ka_row(layer) is not None
    op = get_op(topk=kwargs["topk"], fs=layer._tpd_fs, activation=kwargs["activation"],
                stacked="ka" if ka else mkb_layer is not None)
    head = (kwargs["hidden_states"], kwargs["w1"], kwargs["w2"], kwargs["w1_scale"],
            kwargs["w2_scale"], kwargs["topk_weights"], kwargs["topk_ids"],
            kwargs["experts_start"], logical_ids.to(torch.int32), *operands(layer))
    if mkb_layer is not None:
        head = head + (mkb_layer,)
    elif ka:
        head = head + (mkb_layout.layer_operand(layer),)
    return op(*head, kwargs["topk"], kwargs["activation"], layer._tpd_fs)
