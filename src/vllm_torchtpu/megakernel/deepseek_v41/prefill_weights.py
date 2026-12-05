# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill program's weight families from the stock model's arrays.

The prefill ops (``prefill_stack.PrefillOps``) read every family stacked on
its layer axis. :func:`build_for_rank` builds one worker's families from its
``stock_weights.StockWeights`` (TP shard ``shard``) with a host round trip,
gathering what the prefill reads whole over the TP group:

* shared with the decode program's packing (``program_weights.build``): the
  embedding and layer 0's gate table, the mHC boundaries, the compressors of
  layers 2 / 8 / 14 and 20, the indexers, the Engram projections;
* the encoder's attention as full copies of layers 0-19 (layout ``own``:
  every rank runs all 64 heads of its rows): ``fused_wqa_wkv`` (replicated in
  the stock), ``wq_b`` gathered on its head columns, ``wo_a`` on its group
  columns (the 8 groups of the grouped projection), the sinks of every head
  (``prefill_attn.pack_qa`` / ``pack_qb`` / ``pack_out``); ``wo_b`` from the
  checkpoint, loaded as at TP 1 (:func:`checkpoint_linear`: the stock
  requantizes a row-parallel shard over its own input rows, so the shards'
  scales are not the whole matrix's);
* the MoE: the router (BF16, transposed), the shared expert whole (every TP
  shard's gate and up columns; the
  row-parallel down projection from the checkpoint as at TP 1); the routed
  experts are the decode program's expert-TP blobs (``expert_tp``);
* layer 20's attention norm (the publication).

:func:`decoder_families` gives the decoder layers' attention on the rank's
own TP8 shard (the stock arrays in place, D1 (b)) and
:func:`context_families` the DSpark context update's operands from the stock
draft model.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
from collections.abc import Callable, Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.megakernel.deepseek_v41 import program_weights
from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
    dense,
    engram,
    prefill_attn,
    prefill_engram,
    stack,
)

Arrays = dict[str, Any]
SHARED = "ffn.shared_experts."
SINKS = program_weights.SINKS
# Families the decode program's builder packs the way the prefill reads them.
FROM_DECODE = (
    "embed",
    "first_table",
    "mhc_fn",
    "mhc_params",
    "comp_w2",
    "comp_norms2",
    "comp_wk2",
    "comp_w1",
    "comp_norms1",
    "comp_wk1",
    "idx_w",
    "idx_s",
    "idx_proj",
)

# Host threads requantizing checkpoint weights at load.
LINEAR_THREADS = 4


def _scale(layer: Arrays, prefix: str):
    if prefix + "weight_scale" in layer:
        return layer[prefix + "weight_scale"]
    return layer[prefix + "weight_scale_inv"]


class Checkpoint:
    """The served model's safetensors (``path``: the snapshot directory),
    read by tensor name."""

    def __init__(self, path: str):
        self.path = path
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            self.files = json.load(f)["weight_map"]
        with open(os.path.join(path, "config.json")) as f:
            quant = json.load(f)["quantization_config"]
        self.block = tuple(quant["weight_block_size"])

    def tensor(self, name: str):
        from safetensors import safe_open

        with safe_open(os.path.join(self.path, self.files[name]), "pt") as f:
            return f.get_tensor(name)


def _np_fp8(t) -> np.ndarray:
    import torch

    return t.contiguous().view(torch.uint8).numpy().view(jnp.float8_e4m3fn)


def checkpoint_linear(
    checkpoint: Checkpoint, name: str, out: int, columns: slice | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The FP8 linear ``name`` (checkpoint prefix, e.g.
    ``layers.0.attn.wo_b``; ``out`` its output features: the checkpoint
    stores it [out, in]) as the stock loads it at TP 1 (or for the input
    ``columns`` of a row-parallel shard): the checkpoint's block FP8 weight
    dequantized with its block scales, requantized per output channel over
    its input rows -> (FP8 [in, out], FP32 [out])."""
    import torch

    from vllm_torchtpu.layers.adapter.quantization.fp8 import _dequantize_fp8_linear
    from vllm_torchtpu.layers.core.quantization import quantize_tensor

    w = checkpoint.tensor(name + ".weight")
    s = checkpoint.tensor(name + ".scale")
    if w.ndim != 2 or w.shape[0] != out or w.shape[1] == out:
        raise ValueError(f"{name}.weight {tuple(w.shape)}: expected [{out}, in]")
    if columns is not None:
        block = checkpoint.block[1]
        w, s = w[:, columns], s[:, columns.start // block : columns.stop // block]
    wf = _dequantize_fp8_linear(
        w,
        weight_scale=None,
        weight_scale_inv=s,
        block_quant=True,
        weight_block_size=checkpoint.block,
        out_dtype=torch.float32,
    )
    q, scale = quantize_tensor(wf, quant_dtype=torch.float8_e4m3fn, axis=-1)
    return _np_fp8(q.T), scale.reshape(-1).float().numpy()


def attention_full(
    layer: Arrays,
    gather: Callable[[str, int], np.ndarray],
    wo_b: tuple[np.ndarray, np.ndarray],
) -> dict:
    """One encoder layer's full attention operands from this rank's stock
    arrays ``layer``, ``gather(name, axis)`` (the TP shards of a stock array
    joined on ``axis``, shard order) and the layer's TP 1 ``wo_b`` (weight,
    scale: :func:`checkpoint_linear`)."""
    qa = prefill_attn.pack_qa(
        layer["attn.fused_wqa_wkv.weight"],
        np.asarray(_scale(layer, "attn.fused_wqa_wkv."), np.float32),
        layer["attn.q_norm.weight"],
        layer["attn.kv_norm.weight"],
    )
    qb = prefill_attn.pack_qb(
        gather("attn.wq_b.weight", 1),
        np.asarray(gather("attn.wq_b.weight_scale", 0), np.float32),
    )
    out = prefill_attn.pack_out(
        gather("attn.wo_a.weight", 1),
        np.asarray(gather("attn.wo_a.weight_scale", 0), np.float32),
        wo_b[0],
        wo_b[1],
    )
    return {**{k: np.asarray(v) for k, v in qa.items()}, **qb, **out}


def shared_full(
    gathered: dict[str, np.ndarray], down: tuple[np.ndarray, np.ndarray]
) -> dict[str, np.ndarray]:
    """The whole shared expert of one layer from its TP shards (``gathered``:
    stock name -> [ranks, ...]): every shard's gate columns, then every
    shard's up columns; ``down`` the TP 1 down projection (weight [ranks w,
    H], scale [H]: :func:`checkpoint_linear`), its rows in shard order."""
    up = gathered[SHARED + "gate_up_proj.weight"]  # [ranks, H, 2 w]
    up_s = gathered[SHARED + "gate_up_proj.weight_scale"]  # [ranks, 2 w]
    ranks, w = up.shape[0], up.shape[-1] // 2
    hidden = prefill_attn.HIDDEN
    if up.shape[1] != hidden or np.shape(down[0]) != (ranks * w, hidden):
        raise ValueError(
            f"shared gate_up {up.shape[1:]}, down {np.shape(down[0])}: expected "
            f"[in, out] [{hidden}, {2 * w}] per shard and [{ranks * w}, {hidden}]"
        )

    def gate_then_up(a):  # [ranks, ..., 2 w] -> [..., 2 ranks w]
        a = np.moveaxis(a, 0, -2)
        a = a.reshape(*a.shape[:-2], ranks, 2, w)
        return np.swapaxes(a, -3, -2).reshape(*a.shape[:-3], 2 * ranks * w)

    return {
        "s_w13": gate_then_up(up),
        "s_s13": gate_then_up(up_s)[None, :].astype(np.float32),
        "s_w2": down[0],
        "s_s2": np.asarray(down[1], np.float32)[None],
    }


def engram_families(
    engram_layers: Sequence[Arrays], rows: int
) -> dict[str, np.ndarray]:
    """The Engram projections packed as the prefill's tile reads them."""
    wspec = prefill_engram.PrefillEngramSpec(rows=rows, tile=min(128, rows)).engram.wkv
    return {
        "engram_w": np.stack(
            [dense.pack_weight(wspec, e["wkv"]) for e in engram_layers]
        ),
        "engram_s": np.stack(
            [dense.pack_scales(wspec, e["wkv_scale"]) for e in engram_layers]
        ),
        "engram_qk": np.stack(
            [engram.pack_qk(e["q_weight"], e["k_weight"]) for e in engram_layers]
        ),
    }


def build_for_rank(
    decode_spec: stack.StackSpec,
    weights: Any,
    shard: int,
    group: Any,
    *,
    stripe_rows: int,
    checkpoint: str,
    layers: int = 20,
) -> dict[str, Any]:
    """This worker's prefill families (host arrays; the routed experts are the
    decode program's) from its stock arrays (``weights``:
    ``stock_weights.StockWeights``; ``group`` the TP process group).
    ``decode_spec``: the decode program's spec (the shared families'
    packing); ``stripe_rows``: the window stripe the Engram tile packs for;
    ``checkpoint``: the served model's snapshot directory (``wo_b``);
    ``layers``: the layers the prefill runs (the encoder's 20, or 40)."""
    import torch

    # The decode builder zeroes the families of layers past its spec: the
    # publication (layer 20) and the indexers up to layer 36 need them all.
    if decode_spec.layers <= stack.INDEXER_LAYERS[-1]:
        raise ValueError(
            f"decode_spec covers {decode_spec.layers} layers; the prefill reads "
            f"layers up to {stack.INDEXER_LAYERS[-1]}"
        )
    to_host = program_weights.to_host
    n = len(weights.layers)
    skip = ("ffn.experts.", "engram.embed_tokens.", program_weights.ROPE_CACHE)
    host = [
        {k: to_host(v) for k, v in weights.layers[i].items() if not k.startswith(skip)}
        for i in range(n)
    ]

    def gathered(tensor) -> list[np.ndarray]:
        world = torch.distributed.get_world_size(group)
        parts = [torch.empty_like(tensor) for _ in range(world)]
        torch.distributed.all_gather(parts, tensor.contiguous(), group=group)
        return [to_host(t) for t in parts]

    top = weights.top
    embed = np.concatenate(gathered(top["model.embed_tokens.weight"]))[
        : decode_spec.vocab
    ]
    sinks = [np.concatenate(gathered(weights.layers[i][SINKS])) for i in range(n)]
    engram_layers = []
    for layer in stack.ENGRAM_LAYERS:
        arrays = weights.layers[layer]
        engram_layers.append(
            {
                "wkv": np.concatenate(gathered(arrays["engram.wkv.weight"]), axis=1),
                "wkv_scale": np.concatenate(
                    gathered(arrays["engram.wkv.weight_scale"])
                ),
                "q_weight": to_host(arrays["engram.q_weight"]),
                "k_weight": to_host(arrays["engram.k_weight"]),
            }
        )
    out = program_weights.build(
        decode_spec,
        host,
        {k: to_host(v) for k, v in top.items() if k in ("model.norm.weight",)},
        shard=shard,
        embed=embed,
        first_fn=to_host(weights.layers[0]["hc_attn_fn_broadcast"]),
        engram_layers=engram_layers,
        sinks=sinks,
        only=FROM_DECODE,
    )
    out.update(engram_families(engram_layers, stripe_rows))
    # The encoder's attention, full copies.
    reader = Checkpoint(checkpoint)
    encoder = range(min(layers, 20))
    hidden = prefill_attn.HIDDEN
    # The row-parallel weights are requantized on host threads (torch releases
    # the GIL) while this one gathers the rest.
    pool = concurrent.futures.ThreadPoolExecutor(LINEAR_THREADS)

    def linear(name: str):
        return pool.submit(checkpoint_linear, reader, name, hidden)

    wo_b_of = [linear(f"layers.{i}.attn.wo_b") for i in encoder]
    down_of = [linear(f"layers.{i}.ffn.shared_experts.w2") for i in range(layers)]
    full = []
    for i in encoder:
        stock = weights.layers[i]

        def gather(name, axis, stock=stock):
            return np.concatenate(gathered(stock[name]), axis=axis)

        full.append(attention_full(host[i], gather, wo_b_of[i].result()))
    for name in prefill_attn_names():
        if name == "wa":  # [8 groups, ...] per layer, layers stacked by group
            out[name] = np.concatenate([f[name] for f in full])
        else:
            out[name] = np.stack([f[name] for f in full])
    out["sink"] = np.stack([np.asarray(s, np.float32)[:, None] for s in sinks])
    out["pub_norm"] = np.asarray(host[20]["attn_norm.weight"])[None, None]
    # The MoE.
    gate = np.stack([host[i]["ffn.gate.weight"] for i in range(layers)])
    if gate.shape[-1] != prefill_attn.HIDDEN:  # the stock router is [E, H]
        raise ValueError(f"ffn.gate.weight {gate.shape[1:]}: expected [experts, 5120]")
    bias = np.stack(
        [
            np.asarray(host[i]["ffn.gate.e_score_correction_bias"], np.float32)
            for i in range(layers)
        ]
    )
    out["router_w"] = np.ascontiguousarray(np.swapaxes(gate, 1, 2)).astype(jnp.bfloat16)
    out["router_b"] = bias[:, None, :]
    shared = []
    for i in range(layers):
        stock = weights.layers[i]
        parts = {
            SHARED + "gate_up_proj.weight": np.stack(
                gathered(stock[SHARED + "gate_up_proj.weight"])
            ),
            SHARED + "gate_up_proj.weight_scale": np.stack(
                gathered(_scale(stock, SHARED + "gate_up_proj."))
            ),
        }
        shared.append(shared_full(parts, down_of[i].result()))
    pool.shutdown()
    for name in ("s_w13", "s_s13", "s_w2", "s_s2"):
        out[name] = np.stack([s[name] for s in shared])
    return out


def decoder_families(
    weights: Any, layers: Sequence[int] = range(20, 40)
) -> dict[str, np.ndarray]:
    """The decoder layers' attention operands of this rank (``weights``: its
    ``stock_weights.StockWeights``, TP8 shard in place), stacked on a layer
    axis indexed by model layer (zeros before ``layers``; the decode
    program's packing): the replicated ``dqa_*`` and the rank's ``dqb_*`` /
    ``dwa`` / ``dsa`` / ``dwb`` / ``dsb`` / ``dsink``
    (``prefill_attn.pack_tp8_layer``)."""
    to_host = program_weights.to_host
    per = []
    for i in layers:
        h = {
            k: to_host(v) for k, v in weights.layers[i].items() if k.startswith("attn.")
        }
        per.append(
            prefill_attn.pack_tp8_layer(
                h["attn.fused_wqa_wkv.weight"],
                np.asarray(_scale(h, "attn.fused_wqa_wkv."), np.float32),
                h["attn.q_norm.weight"],
                h["attn.kv_norm.weight"],
                h["attn.wq_b.weight"],
                np.asarray(_scale(h, "attn.wq_b."), np.float32),
                h["attn.wo_a.weight"],
                np.asarray(_scale(h, "attn.wo_a."), np.float32),
                h["attn.wo_b.weight"],
                np.asarray(_scale(h, "attn.wo_b."), np.float32),
                to_host(weights.layers[i][SINKS]),
            )
        )
    first = layers[0]

    def by_layer(values):
        a = np.stack([np.asarray(v) for v in values])
        return np.concatenate([np.zeros((first, *a.shape[1:]), a.dtype), a])

    return {"d" + k: by_layer([p[k] for p in per]) for k in per[0]}


def context_families(spec: Any, draft_model: Any, rank: int) -> dict[str, np.ndarray]:
    """The DSpark context update's operands of kernel rank ``rank``
    (``spec``: ``prefill_dspark.ContextSpec``) from the stock draft model:
    ``ctx_main_norm`` [1, 5120], ``ctx_gamma_kv`` [3, 512], the rank's
    ``main_proj`` window ``ctx_main_w`` / ``ctx_main_s`` (leading layer axis
    of one) and the draft layers' KV columns ``ctx_w`` / ``ctx_s``."""
    from vllm_torchtpu.megakernel.deepseek_v41 import draft_weights
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import draft

    to_host = program_weights.to_host
    tensors, top = draft_weights.collect(draft_model)
    d = spec.draft
    main_w = draft.main_proj_in_out(to_host(top["model.main_proj.weight"]))
    main_s = np.asarray(to_host(_scale(top, "model.main_proj.")), np.float32)
    main = draft.pack_main_proj(d, main_w, main_s, d.shard(rank))
    ctx = [
        draft.pack_context(
            d,
            to_host(t["attn.fused_wqa_wkv.weight"]),
            np.asarray(to_host(_scale(t, "attn.fused_wqa_wkv.")), np.float32),
        )
        for t in tensors
    ]
    return {
        "ctx_main_norm": np.asarray(to_host(top["model.main_norm.weight"]))[None],
        "ctx_gamma_kv": np.stack(
            [np.asarray(to_host(t["attn.kv_norm.weight"])) for t in tensors]
        ),
        "ctx_main_w": np.asarray(main[0])[None],
        "ctx_main_s": np.asarray(main[1])[None],
        "ctx_w": np.stack([np.asarray(c[0]) for c in ctx]),
        "ctx_s": np.stack([np.asarray(c[1]) for c in ctx]),
    }


def prefill_attn_names() -> tuple[str, ...]:
    return ("qa_w", "qa_s", "qa_g", "qb_w", "qb_s", "wa", "sa", "wb", "sb")


__all__ = [
    "FROM_DECODE",
    "Checkpoint",
    "attention_full",
    "checkpoint_linear",
    "context_families",
    "decoder_families",
    "build_for_rank",
    "engram_families",
    "shared_full",
]
