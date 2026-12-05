# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark draft call's operands from the stock draft model.

In the aggregate role the runner loads the stock DSpark draft
(``DSparkDeepseekV41ForCausalLM``, three ``DeepseekV41DecoderLayer`` plus
``main_proj`` / ``main_norm`` and the Markov head) at the target's TP 8 with
expert parallelism and the stock load-time conversions; it shares the
target's embedding and head. :func:`build_for_rank` turns one worker's arrays
into the draft call's operands (``kernels/draft.py``: :func:`draft.weight_shapes`
and :data:`draft.VMEM_NAMES`): attention as the target's (``attn_input`` /
``attn_output.pack_layer`` of the rank's slices), ``mhc`` blocks, the router,
the shared expert, ``main_proj``'s window, the context-KV columns of
``fused_wqa_wkv``, the Markov rows. The routed experts (EP, stock GMM
storage) are the stock per-layer tensors, read in place; the embedding and
the head rows are the target program's operands (the same arrays).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.megakernel.deepseek_v41 import program_weights
from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
    attn_input,
    attn_output,
    draft,
    mhc,
    moe,
)

Arrays = Mapping[str, Any]
ROUTED = "ffn.experts.routed_experts."
EXPERTS = {
    "x_w13": "w13_weight",
    "x_w1s": "w13_weight_scale",
    "x_w2": "w2_weight",
    "x_w2s": "w2_weight_scale",
}
ROPE_CACHE = "attn.rotary_emb.cos_sin_cache"
# Families the target program already holds (the same arrays).
SHARED_WITH_TARGET = {"embed": "embed", "head_w": "lm_head"}
MARKOV = ("model.markov_head.markov_w1.weight", "model.markov_head.markov_w2.weight")
# The draft model's arrays outside its layers that the draft call reads.
TOP_NAMES = (
    *MARKOV,
    "model.main_proj.weight",
    "model.main_proj.weight_scale",
    "model.main_proj.weight_scale_inv",
    "model.main_norm.weight",
    "model.norm.weight",
)


def _scale(arrays: Arrays, prefix: str):
    """A linear layer's per-channel scale (``weight_scale`` or, on the FP8
    linear adapters, ``weight_scale_inv``)."""
    for name in ("weight_scale", "weight_scale_inv"):
        if prefix + name in arrays:
            return arrays[prefix + name]
    raise KeyError(f"{prefix}weight_scale")


def _mix_weight(fn) -> np.ndarray:
    """The stock boundary ``fn`` in the kernel's BF16 [20480, 128] packing
    (already packed at load, or the FP32 [24, 20480] before)."""
    fn = np.asarray(fn)
    if fn.shape == (mhc.MIXES, mhc.WIDTH):
        return mhc.pack_mix_weight(fn)
    return fn


def build(
    spec: draft.DraftSpec,
    layers: Sequence[Arrays],
    top: Arrays,
    *,
    shard: int,
    max_position: int,
    sinks: Sequence[np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """``(weights, vmem)`` host arrays of TP shard ``shard`` (``vmem["sink"]``
    the tp8 core's heads, ``vmem["sink_dp8"]`` with ``sinks`` the dp8 core's):
    ``layers[i]``
    the stock arrays of draft layer ``i`` (names relative to the layer),
    ``top`` the rest by name relative to the draft model
    (``model.main_proj.weight``, ``model.markov_head.markov_w1.weight``, ...,
    the Markov tables whole); ``sinks[i]`` layer ``i``'s sinks of every shard
    ([64], shard order; the attention-DP core's heads). The families the
    target holds (:data:`SHARED_WITH_TARGET`) are not built."""
    if len(layers) != draft.LAYERS:
        raise ValueError(f"{len(layers)} draft layers, the draft runs {draft.LAYERS}")
    shapes = draft.weight_shapes(spec, max_position)
    att = spec.attention

    def attn_in(name):
        return np.stack(
            [
                attn_input.pack_layer(
                    att.input,
                    layer["attn.fused_wqa_wkv.weight"],
                    _scale(layer, "attn.fused_wqa_wkv."),
                    layer["attn.wq_b.weight"],
                    _scale(layer, "attn.wq_b."),
                    0,
                )[name]
                for layer in layers
            ]
        )

    def attn_out(name):
        return np.stack(
            [
                attn_output.pack_layer(
                    att.output,
                    layer["attn.wo_a.weight"],
                    _scale(layer, "attn.wo_a."),
                    layer["attn.wo_b.weight"],
                    _scale(layer, "attn.wo_b."),
                    0,
                )[name]
                for layer in layers
            ]
        )

    def context(i):
        return np.stack(
            [
                np.asarray(
                    draft.pack_context(
                        spec,
                        layer["attn.fused_wqa_wkv.weight"],
                        _scale(layer, "attn.fused_wqa_wkv."),
                    )[i]
                )
                for layer in layers
            ]
        )

    def main_proj(i):
        weight = draft.main_proj_in_out(top["model.main_proj.weight"])
        scale = _scale(top, "model.main_proj.")
        return draft.pack_main_proj(spec, weight, scale, shard)[i][None]

    def mhc_params():
        blocks = [
            mhc.pack_params(
                layer[f"{part}_norm.weight"],
                layer[f"hc_{part}_scale"],
                layer[f"hc_{part}_base"],
            )
            for layer in layers
            for part in ("attn", "ffn")
        ]
        final = mhc.pack_params(
            top["model.norm.weight"], np.zeros(3), np.zeros(mhc.MIXES)
        )
        return np.stack([*blocks, final])

    def router(i):
        return np.stack(
            [
                np.asarray(
                    moe.pack_router(
                        layer["ffn.gate.weight"],
                        layer["ffn.gate.e_score_correction_bias"],
                    )[i]
                )
                for layer in layers
            ]
        )

    def shared(i):
        return np.stack(
            [
                program_weights.shared_expert(spec.moe, layer, shard)[i]
                for layer in layers
            ]
        )

    rope = np.asarray(layers[0][ROPE_CACHE], np.float32)[:max_position]
    builders = {
        "rope_pairs": lambda: draft.rope_pairs(rope),
        "main_w": lambda: main_proj(0),
        "main_s": lambda: main_proj(1),
        "ctx_w": lambda: context(0),
        "ctx_s": lambda: context(1),
        **{
            name: (lambda name=name: attn_in(name))
            for name in ("qa_w", "qa_s", "qb_w", "qb_s")
        },
        **{
            name: (lambda name=name: attn_out(name))
            for name in ("wa", "sa", "wb", "sb")
        },
        "mhc_fn": lambda: np.stack(
            [
                _mix_weight(layer[f"hc_{part}_fn"])
                for layer in layers
                for part in ("attn", "ffn")
            ]
        ),
        "mhc_params": mhc_params,
        "router_w": lambda: router(0),
        "router_b": lambda: router(1),
        **{
            name: (lambda i=i: shared(i))
            for i, name in enumerate(
                ("shared_w13", "shared_s13", "shared_w2", "shared_s2")
            )
        },
        **{
            name: (
                lambda key=key: np.stack(
                    [np.asarray(layer[ROUTED + key]) for layer in layers]
                )
            )
            for name, key in EXPERTS.items()
        },
        "markov_w1": lambda: draft.pack_markov_embed(
            top["model.markov_head.markov_w1.weight"]
        ),
        "markov_w2": lambda: draft.pack_markov_head(
            spec, top["model.markov_head.markov_w2.weight"], shard
        ),
    }
    weights: dict[str, np.ndarray] = {}
    for name, (shape, dtype) in shapes.items():
        if name in SHARED_WITH_TARGET or name in spec.per_layer:
            continue
        value = np.asarray(builders[name]())
        if name == "rope_pairs" and value.shape[0] < shape[0]:  # pad the last rows
            value = np.concatenate(
                [value, np.repeat(value[-1:], shape[0] - value.shape[0], 0)]
            )
        if value.shape != shape or value.dtype != jnp.dtype(dtype):
            raise ValueError(
                f"draft {name}: built {value.shape} {value.dtype}, the draft call "
                f"reads {shape} {jnp.dtype(dtype)}"
            )
        weights[name] = value

    vmem = {
        "main_norm": np.asarray(top["model.main_norm.weight"])[None],
        "gamma_q": np.stack(
            [np.asarray(layer["attn.q_norm.weight"]) for layer in layers]
        ),
        "gamma_kv": np.stack(
            [np.asarray(layer["attn.kv_norm.weight"]) for layer in layers]
        ),
        # tp8: this shard's 8 heads per layer.
        "sink": np.stack(
            [
                np.asarray(layer["attn.attn_sink"], np.float32)[:, None]
                for layer in layers
            ]
        ),
    }
    if sinks is not None:
        # dp8: the owner's core runs all 64 heads in kernel-rank order.
        order = [spec.shard(r) for r in range(spec.ranks)]
        vmem["sink_dp8"] = np.stack(
            [
                np.asarray(s, np.float32).reshape(spec.ranks, -1)[order].reshape(-1, 1)
                for s in sinks
            ]
        )
    return weights, vmem


def collect(draft_model: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The stock draft model's device tensors: per layer by name relative to
    the layer, and the rest by name relative to the draft model."""
    inner = draft_model.model
    layers = []
    for layer in inner.layers:
        arrays = dict(layer.named_parameters())
        arrays.update(layer.named_buffers())
        layers.append(arrays)
    top = {}
    for name, value in [*draft_model.named_parameters(), *draft_model.named_buffers()]:
        if not name.startswith("model.layers.") and not name.startswith("lm_head"):
            top[name] = value
    return layers, top


def build_for_rank(
    spec: draft.DraftSpec, draft_model: Any, shard: int, group, max_position: int
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """This worker's draft operands (TP shard ``shard``; ``group`` the TP
    process group): every family from the stock draft model's arrays (host
    round trip), the Markov tables and the sinks gathered over the group when
    they are sharded; ``spec.per_layer`` families are the stock per-layer
    tensors themselves (lists of 3)."""
    import torch

    to_host = program_weights.to_host
    tensors, top_tensors = collect(draft_model)
    skip = ("attn._tpu_rope_cache", "engram.")
    if spec.per_layer:  # read in place: not copied to the host
        skip += ("ffn.experts.",)
    layers = [
        {k: to_host(v) for k, v in arrays.items() if not k.startswith(skip)}
        for arrays in tensors
    ]

    def gathered(tensor) -> np.ndarray:
        world = torch.distributed.get_world_size(group)
        parts = [torch.empty_like(tensor) for _ in range(world)]
        torch.distributed.all_gather(parts, tensor.contiguous(), group=group)
        return np.concatenate([to_host(t) for t in parts], axis=0)

    top = {}
    for name, tensor in top_tensors.items():
        if name not in TOP_NAMES:
            continue
        if name in MARKOV and tensor.shape[0] < draft.VOCAB:  # vocab-sharded
            top[name] = gathered(tensor)[: draft.VOCAB]
        else:
            top[name] = to_host(tensor)
    sinks = [gathered(arrays["attn.attn_sink"]) for arrays in tensors]
    weights, vmem = cast(
        tuple[dict[str, Any], dict[str, np.ndarray]],
        build(spec, layers, top, shard=shard, max_position=max_position, sinks=sinks),
    )
    for name in spec.per_layer:  # the stock per-layer tensors themselves
        weights[name] = [arrays[ROUTED + EXPERTS[name]] for arrays in tensors]
    return weights, vmem
