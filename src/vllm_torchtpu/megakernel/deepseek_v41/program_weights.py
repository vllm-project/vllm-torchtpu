# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The decode stack's weight operands built from the stock model's arrays.

:func:`build` turns one rank's stock arrays (``stock_weights.StockWeights``
as host arrays, names relative to the decoder layer or the language model)
into every operand of ``stack.StackSpec.weight_shapes`` for the first
``spec.layers`` layers. Rank ``k`` of the kernel mesh holds the stock shard of
TP rank ``shard_of_rank[k]``; its arrays are that shard's.

Each family is one of (:data:`FORMS`):

* ``stock``: per layer exactly the stock array (the stack stacks them on a
  leading layer axis): the attention FP8 weights, the mHC ``fn`` (the stock
  load-time BF16 packing), the routed experts (GMM ``uint8`` words and the
  4-D block scales, EP 8) and the head;
* ``packed``: a kernel layout made from the stock arrays: per-column scales
  as lane rows, the norm / sink / mHC parameter blocks, the router (its
  transpose), the shared expert (gate and up tiles interleaved), the
  replicated embedding (``uint32`` row pairs, every vocab shard), the
  layer-0 boundary table, the paired RoPE tables, the Engram ``wkv`` (every
  column shard) and token map;
* ``placeholder``: zeros (a family no layer of the program reads).

The compressor families (``comp_*``: the KV sources L2/8/14 at ratio 2, L20 at
ratio 1) and the indexer families (``idx_*``: the eight index layers) are
built for the sources and index layers among the first ``spec.layers``
layers, zeros for the others.

The Engram tables are not built here: they stay in pinned host memory
(``engram.fill_host_layer``); nor are the expert-TP blobs (``experts_layout=
"tp"``, ``expert_tp``), which need other ranks' experts.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any, cast

import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
    attn_input,
    attn_output,
    compressor,
    dense,
    engram,
    head,
    indexer,
    mhc,
    moe,
    stack,
)

ROUTED = "ffn.experts.routed_experts."
SHARED = "ffn.shared_experts."

FORMS = {
    "embed": "packed",
    "first_table": "packed",
    "mhc_fn": "stock",
    "mhc_params": "packed",
    "attn_params": "packed",
    "rope_pairs": "packed",
    "qa_w": "stock",
    "qa_s": "packed",
    "qb_w": "stock",
    "qb_s": "packed",
    "wa_w": "stock",
    "wa_s": "packed",
    "wb_w": "stock",
    "wb_s": "packed",
    "idx_w": "stock",
    "idx_s": "packed",
    "idx_proj": "packed",
    "comp_w2": "stock",
    "comp_norms2": "packed",
    "comp_wk2": "packed",
    "comp_w1": "stock",
    "comp_norms1": "packed",
    "comp_wk1": "packed",
    "router_w": "packed",
    "router_b": "packed",
    "shared_w13": "packed",
    "shared_s13": "packed",
    "shared_w2": "packed",
    "shared_s2": "packed",
    "x_w13": "stock",
    "x_w1s": "stock",
    "x_w2": "stock",
    "x_w2s": "stock",
    "x_w": "expert-TP",
    "engram_table": "host",
    "engram_wkv": "packed",
    "engram_wkv_s": "packed",
    "engram_qk": "packed",
    "token_map": "packed",
    "lm_head": "stock",
}

Arrays = Mapping[str, np.ndarray]


def check_spec(spec: stack.StackSpec) -> None:
    if spec.experts_layout == "ep" and (spec.expert_words, spec.expert_scales) != (
        "u8",
        "blocked",
    ):
        raise NotImplementedError(
            "the stack reads the stock GMM experts in place: build it with "
            'expert_words="u8", expert_scales="blocked"'
        )
    if spec.engram_host is None:
        raise NotImplementedError(
            "the serving Engram tables are host-resident: set engram_host"
        )
    missing = set(spec.weight_shapes()) - set(FORMS)
    if missing:
        raise NotImplementedError(f"no stock source for {sorted(missing)}")


SINKS = "attn.attn_sink"
COMPRESSOR = "attn.compressor."
INDEXER = "attn.indexer."


def _attn_params(
    layer: Arrays, sinks: np.ndarray | None, shard_of_rank: Sequence[int]
) -> np.ndarray:
    """q_norm, kv_norm, this shard's 8 sinks (lane-broadcast) and, for the
    attention-DP core, all 64 sinks in its head order (lane 0): core head
    ``8 g + j`` is mesh rank ``g``'s head ``j``, i.e. the stock head
    ``8 shard_of_rank[g] + j``. ``sinks``: every shard's sinks [64] in shard
    order (None: zeros, the DP rows unused)."""
    block = np.zeros((stack.ATTN_PARAM_ROWS, stack.LANES), np.float32)
    q_rows, kv_rows = stack.Q_LORA // stack.LANES, stack.KV_DIM // stack.LANES
    block[:q_rows] = np.asarray(layer["attn.q_norm.weight"], np.float32).reshape(
        q_rows, stack.LANES
    )
    block[q_rows : q_rows + kv_rows] = np.asarray(
        layer["attn.kv_norm.weight"], np.float32
    ).reshape(kv_rows, stack.LANES)
    block[16:24] = np.asarray(layer[SINKS], np.float32)[:, None]
    if sinks is not None:
        by_shard = np.asarray(sinks, np.float32).reshape(len(shard_of_rank), -1)
        block[24:88, 0] = by_shard[list(shard_of_rank)].reshape(-1)
    return block


def _compressor_weight(spec: compressor.CompressorSpec, layer: Arrays) -> np.ndarray:
    """The stock ``fused_wkv_wgate`` ([width, hidden], or [hidden, width] once
    flipped) as the kernel's [hidden, width]."""
    weight = np.asarray(layer[COMPRESSOR + "fused_wkv_wgate.weight"])
    if weight.shape == (spec.width, spec.hidden):
        weight = weight.T
    return compressor.pack_weight(spec, weight)


def _scale(layer: Arrays, prefix: str):
    """A linear layer's per-channel scale (``weight_scale``, or
    ``weight_scale_inv`` on the FP8 linear adapters)."""
    if prefix + "weight_scale" in layer:
        return layer[prefix + "weight_scale"]
    return layer[prefix + "weight_scale_inv"]


def _shared(spec: stack.StackSpec, layer: Arrays, shard: int):
    return shared_expert(spec.moe, layer, shard)


def shared_expert(m: moe.MoESpec, layer: Arrays, shard: int):
    """The stock shard's shared expert as ``moe.pack_shared`` reads the whole
    expert (zeros outside the shard's columns)."""
    width, full = m.shared_width, m.shared
    lo, hi = shard * width, (shard + 1) * width
    up = np.asarray(layer[SHARED + "gate_up_proj.weight"])
    up_s = np.asarray(_scale(layer, SHARED + "gate_up_proj."), np.float32)
    down = np.asarray(layer[SHARED + "down_proj.weight"])
    w13 = np.zeros((up.shape[0], 2 * full), up.dtype)
    s13 = np.zeros(2 * full, np.float32)
    w13[:, lo:hi], w13[:, full + lo : full + hi] = up[:, :width], up[:, width:]
    s13[lo:hi], s13[full + lo : full + hi] = up_s[:width], up_s[width:]
    w2 = np.zeros((full, down.shape[1]), down.dtype)
    w2[lo:hi] = down
    out = moe.pack_shared(m, shard, w13, s13, w2, _scale(layer, SHARED + "down_proj."))
    return [np.asarray(a) for a in out]


def _stack(arrays: Sequence[np.ndarray]) -> np.ndarray:
    return np.stack([np.asarray(a) for a in arrays])


def build(
    spec: stack.StackSpec,
    layers: Sequence[Arrays],
    top: Arrays,
    *,
    shard: int,
    embed: np.ndarray | None = None,
    first_fn: np.ndarray | None = None,
    rope: tuple[np.ndarray, np.ndarray] | None = None,
    engram_layers: Sequence[Arrays] = (),
    token_map: np.ndarray | None = None,
    sinks: Sequence[np.ndarray] | None = None,
    only: Collection[str] | None = None,
) -> dict[str, np.ndarray]:
    """Rank operands (sharded families without the rank axis) of ``spec``
    (those in ``only``, default all): ``layers[i]`` / ``top`` this rank's stock
    arrays of layer ``i`` and the rest of the language model (TP shard
    ``shard``); ``embed`` the whole ``[vocab, 5120]`` BF16 embedding (every
    vocab shard, in shard order); ``first_fn`` layer 0's FP32 ``fn`` summed over
    the hc copies [24, 5120] (the stock ``hc_attn_fn_broadcast``); ``rope`` the
    stock cos/sin caches of an SWA and a compressed layer ([positions, 64]
    FP32); ``engram_layers`` per Engram layer (1, 14) ``wkv`` FP8 [6144, 25600]
    and its column scale (every column shard), ``q_weight`` and ``k_weight``
    [4, 5120]; ``token_map`` the compressed-vocab map; ``sinks[i]`` layer
    ``i``'s sinks of every shard ([64], shard order; the attention-DP rows)."""
    check_spec(spec)
    n = spec.layers
    if len(layers) < n:
        raise ValueError(f"{len(layers)} layers given, the stack runs {n}")
    layers = layers[:n]
    ai, ospec = spec.attn_input, spec.attn_output
    if not isinstance(ospec, attn_output.OutputSpec):
        raise NotImplementedError(
            "full-DP attention (StackSpec.own) has no packed operands"
        )
    ao: attn_output.OutputSpec = ospec
    shapes = spec.weight_shapes()

    def first_table():
        l0 = layers[0]
        # Host arrays: the per-bucket program bakes them in as constants.
        table = mhc.first_boundary_table(
            jnp.asarray(embed),
            np.asarray(first_fn, np.float32),
            np.asarray(l0["hc_attn_scale"], np.float32),
            np.asarray(l0["hc_attn_base"], np.float32),
            spec.mhc.constants.norm_eps,
        )
        packed = head.pack_first_table(np.asarray(table))
        rows = shapes["first_table"][0][0]  # whole sublane tiles
        return np.concatenate(
            [packed, np.zeros((rows - packed.shape[0], packed.shape[1]), packed.dtype)]
        )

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

    def attn_in(name):
        return _stack(
            [
                attn_input.pack_layer(
                    ai,
                    layer["attn.fused_wqa_wkv.weight"],
                    layer["attn.fused_wqa_wkv.weight_scale"],
                    layer["attn.wq_b.weight"],
                    layer["attn.wq_b.weight_scale"],
                    0,
                )[name]
                for layer in layers
            ]
        )

    def attn_out(key):
        return _stack(
            [
                attn_output.pack_layer(
                    ao,
                    layer["attn.wo_a.weight"],
                    layer["attn.wo_a.weight_scale"],
                    layer["attn.wo_b.weight"],
                    layer["attn.wo_b.weight_scale"],
                    0,
                )[key]
                for layer in layers
            ]
        )

    def per_source(sources, make, shape):
        """``make(layer arrays)`` for each of ``sources`` the program runs,
        zeros of ``shape`` for the others."""
        return _stack([make(layers[s]) if s < n else np.zeros(shape) for s in sources])

    def comp(name: str, ratio: int):
        cspec = spec.compressor_spec(ratio)
        sources = stack.RATIO2_SOURCES if ratio == 2 else (stack.CANDIDATE_SOURCE,)
        shape, dtype, _ = shapes[f"{name}{ratio}"]
        make = {
            "comp_w": lambda layer: _compressor_weight(cspec, layer),
            "comp_norms": lambda layer: compressor.pack_norms(
                layer[COMPRESSOR + "norm.weight"], layer[INDEXER + "k_norm.weight"]
            ),
            "comp_wk": lambda layer: compressor.pack_wk(
                np.asarray(layer[INDEXER + "wk.weight"])
            ),
        }[name]
        return per_source(sources, make, shape[1:]).astype(jnp.dtype(dtype))

    wq_b = spec.index_wq_b

    def idx(name: str):
        shape, dtype, _ = shapes[name]
        make = {
            "idx_w": lambda layer: dense.pack_weight(
                wq_b, np.asarray(layer[INDEXER + "wq_b.weight"])
            ),
            "idx_s": lambda layer: dense.pack_scales(
                wq_b, np.asarray(layer[INDEXER + "wq_b.weight_scale"], np.float32)
            ),
            "idx_proj": lambda layer: indexer.pack_weights_proj(
                np.asarray(layer[INDEXER + "weights_proj.weight"])
            ),
        }[name]
        return per_source(stack.INDEXER_LAYERS, make, shape[1:]).astype(
            jnp.dtype(dtype)
        )

    def router(i):
        return _stack(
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
        return _stack([_shared(spec, layer, shard)[i] for layer in layers])

    wkv = spec.engram.wkv
    builders = {
        "embed": lambda: head.pack_embedding(cast(np.ndarray, embed)),
        "first_table": first_table,
        "mhc_fn": lambda: _stack(
            [layer[f"hc_{part}_fn"] for layer in layers for part in ("attn", "ffn")]
        ),
        "mhc_params": mhc_params,
        "attn_params": lambda: _stack(
            [
                _attn_params(
                    layer, None if sinks is None else sinks[i], spec.shard_of_rank
                )
                for i, layer in enumerate(layers)
            ]
        ),
        "rope_pairs": lambda: np.stack(
            [np.asarray(t, np.float32).reshape(-1, 2 * t.shape[1]) for t in rope or ()]
        ),
        **{
            name: (lambda name=name: attn_in(name))
            for name in ("qa_w", "qa_s", "qb_w", "qb_s")
        },
        **{
            name: (lambda key=key: attn_out(key))
            for name, key in (
                ("wa_w", "wa"),
                ("wa_s", "sa"),
                ("wb_w", "wb"),
                ("wb_s", "sb"),
            )
        },
        **{
            f"{name}{ratio}": (lambda name=name, ratio=ratio: comp(name, ratio))
            for name in ("comp_w", "comp_norms", "comp_wk")
            for ratio in (2, 1)
        },
        **{
            name: (lambda name=name: idx(name))
            for name in ("idx_w", "idx_s", "idx_proj")
        },
        "router_w": lambda: router(0),
        "router_b": lambda: router(1),
        **{
            name: (lambda i=i: shared(i))
            for i, name in enumerate(
                ("shared_w13", "shared_s13", "shared_w2", "shared_s2")
            )
        },
        **{
            name: (lambda key=key: _stack([layer[ROUTED + key] for layer in layers]))
            for name, key in (
                ("x_w13", "w13_weight"),
                ("x_w1s", "w13_weight_scale"),
                ("x_w2", "w2_weight"),
                ("x_w2s", "w2_weight_scale"),
            )
        },
        "engram_wkv": lambda: _stack(
            [dense.pack_weight(wkv, e["wkv"]) for e in engram_layers]
        ),
        "engram_wkv_s": lambda: _stack(
            [dense.pack_scales(wkv, e["wkv_scale"]) for e in engram_layers]
        ),
        "engram_qk": lambda: _stack(
            [engram.pack_qk(e["q_weight"], e["k_weight"]) for e in engram_layers]
        ),
        "token_map": lambda: engram.pack_token_map(cast(np.ndarray, token_map)),
        "lm_head": lambda: np.asarray(top["lm_head.weight"]),
    }
    out: dict[str, np.ndarray] = {}
    for name, form in FORMS.items():
        if form == "host" or (only is not None and name not in only):
            continue
        if name not in shapes:  # the other layout's experts
            continue
        if spec.experts_layout == "tp" and name.startswith("x_"):
            continue
        shape, dtype, _ = shapes[name]
        value = (
            np.zeros(shape, jnp.dtype(dtype))
            if form == "placeholder"
            else builders[name]()
        )
        if value.shape != shape or value.dtype != jnp.dtype(dtype):
            raise ValueError(
                f"{name}: built {value.shape} {value.dtype}, the stack reads "
                f"{shape} {jnp.dtype(dtype)}"
            )
        out[name] = value
    return out


# Full DP's attention families: every head and wo_a group, the whole wo_b.
OWNER_FAMILIES = ("qb_w", "qb_s", "wa_w", "wa_s", "wb_w", "wb_s")


def build_owner_for_rank(
    spec: stack.StackSpec, weights, group, checkpoint: str
) -> dict[str, np.ndarray]:
    """Full DP's attention families (:data:`OWNER_FAMILIES`, host arrays) of
    ``spec`` (``spec.own``) as the stock loads them at TP 1: ``wq_b`` and
    ``wo_a`` (column-parallel: each column's scale is its shard's) joined
    from the TP shards over ``group``, one layer at a time; ``wo_b`` from
    the served checkpoint ``checkpoint``
    (``prefill_weights.checkpoint_linear``: a row-parallel shard's scales
    are its own rows', not the whole matrix's). Heads in the attention-DP
    core's order (:func:`_attn_params`): core head group ``g`` is shard
    ``spec.shard_of_rank[g]``'s, for q_b's columns, wo_a's groups and
    wo_b's input rows alike."""
    import torch

    from vllm_torchtpu.megakernel.deepseek_v41 import prefill_weights

    if not spec.own:
        raise ValueError("the owner families are full DP's (StackSpec.own)")
    ai, ao = spec.attn_input, spec.attn_output
    assert isinstance(ao, attn_output.OwnerOutputSpec)
    reader = prefill_weights.Checkpoint(checkpoint)
    world = torch.distributed.get_world_size(group)

    order = list(spec.shard_of_rank)

    def gathered(tensor, axis: int) -> np.ndarray:
        """The TP shards of ``tensor`` (all-gathered in shard order) joined
        on ``axis`` in the core's group order."""
        parts = [torch.empty_like(tensor) for _ in range(world)]
        torch.distributed.all_gather(parts, tensor.contiguous(), group=group)
        return np.concatenate([to_host(parts[shard]) for shard in order], axis=axis)

    per = []
    for i in range(spec.layers):
        stock = weights.layers[i]
        qb = attn_input.pack_layer(
            ai,
            to_host(stock["attn.fused_wqa_wkv.weight"]),
            to_host(stock["attn.fused_wqa_wkv.weight_scale"]),
            gathered(stock["attn.wq_b.weight"], 1),
            np.asarray(gathered(stock["attn.wq_b.weight_scale"], 0), np.float32),
            0,
        )
        wo_b, wo_b_scale = prefill_weights.checkpoint_linear(
            reader, f"layers.{i}.attn.wo_b", stack.HIDDEN
        )
        rows = wo_b.shape[0] // len(order)  # one wo_a group's outputs
        wo_b = np.concatenate([wo_b[s * rows : (s + 1) * rows] for s in order])
        out = attn_output.pack_owner_layer(
            ao,
            gathered(stock["attn.wo_a.weight"], 1),
            np.asarray(gathered(stock["attn.wo_a.weight_scale"], 0), np.float32),
            wo_b,
            wo_b_scale,
        )
        per.append(
            {
                "qb_w": qb["qb_w"],
                "qb_s": qb["qb_s"],
                "wa_w": out["wa"],
                "wa_s": out["sa"],
                "wb_w": out["wb"],
                "wb_s": out["sb"],
            }
        )
    shapes = spec.weight_shapes()
    result = {}
    for name in OWNER_FAMILIES:
        # wo_a: layer l's group g at 8 l + g.
        join = np.concatenate if name in ("wa_w", "wa_s") else np.stack
        value = join([np.asarray(p[name]) for p in per])
        shape, dtype, _ = shapes[name]
        if value.shape != shape or value.dtype != jnp.dtype(dtype):
            raise ValueError(
                f"{name}: built {value.shape} {value.dtype}, the stack reads "
                f"{shape} {jnp.dtype(dtype)}"
            )
        result[name] = value
    return result


ROPE_CACHE = "attn.rotary_emb.cos_sin_cache"


def to_host(tensor) -> np.ndarray:
    """A torch tensor as a host array of its JAX dtype (BF16 / FP8 by bits)."""
    import torch

    views = {
        torch.bfloat16: (torch.uint16, jnp.dtype(jnp.bfloat16)),
        torch.float8_e4m3fn: (torch.uint8, jnp.dtype(jnp.float8_e4m3fn)),
    }
    tensor = tensor.detach()
    if tensor.dtype in views:
        bits, dtype = views[tensor.dtype]
        return tensor.view(bits).cpu().numpy().view(dtype)
    return tensor.cpu().numpy()


def build_for_rank(spec: stack.StackSpec, weights, shard: int, group) -> dict:
    """This worker's operands of ``spec`` from its ``stock_weights.StockWeights``
    (TP shard ``shard``; ``group`` the TP process group, whose ranks are the TP
    shards): every family except the ``per_layer`` ones as host arrays, the
    vocab-sharded embedding and the column-sharded Engram ``wkv`` gathered over
    the group first (and every layer's sinks). ``per_layer`` families are the
    stock tensors themselves (lists of ``spec.layers``)."""
    import torch

    n = spec.layers
    expert_names = {
        "x_w13": "w13_weight",
        "x_w1s": "w13_weight_scale",
        "x_w2": "w2_weight",
        "x_w2s": "w2_weight_scale",
    }
    skip = ("ffn.experts.", "engram.embed_tokens.", ROPE_CACHE, "attn._tpu_rope_cache")
    layers = [
        {k: to_host(v) for k, v in weights.layers[i].items() if not k.startswith(skip)}
        for i in range(n)
    ]
    if spec.experts_layout == "ep" and not spec.per_layer:
        for i in range(n):
            for key in expert_names.values():
                layers[i][ROUTED + key] = to_host(weights.layers[i][ROUTED + key])

    def gathered(tensor, axis: int) -> np.ndarray:
        world = torch.distributed.get_world_size(group)
        parts = [torch.empty_like(tensor) for _ in range(world)]
        torch.distributed.all_gather(parts, tensor.contiguous(), group=group)
        return np.concatenate([to_host(t) for t in parts], axis=axis)

    top = weights.top
    embed = gathered(top["model.embed_tokens.weight"], 0)[: spec.vocab]
    sinks = [gathered(weights.layers[i][SINKS], 0) for i in range(n)]
    engram_layers = []
    for layer in stack.ENGRAM_LAYERS:
        if layer < n:
            arrays = weights.layers[layer]
            engram_layers.append(
                {
                    "wkv": gathered(arrays["engram.wkv.weight"], 1),
                    "wkv_scale": gathered(arrays["engram.wkv.weight_scale"], 0),
                    "q_weight": to_host(arrays["engram.q_weight"]),
                    "k_weight": to_host(arrays["engram.k_weight"]),
                }
            )
    while len(engram_layers) < 2:  # an Engram layer past the program's layers
        first = engram_layers[0]
        engram_layers.append({k: np.zeros_like(v) for k, v in first.items()})
    # The SWA table from layer 0, the compressed one from the first compressor
    # source (layer 2).
    source = stack.COMPRESSOR_SOURCES[0]
    rope = (
        to_host(weights.layers[0][ROPE_CACHE]),
        to_host(weights.layers[source][ROPE_CACHE]),
    )
    out: dict[str, Any] = build(
        spec,
        layers,
        {
            k: to_host(v)
            for k, v in top.items()
            if k in ("model.norm.weight", "lm_head.weight")
        },
        shard=shard,
        embed=embed,
        first_fn=to_host(weights.layers[0]["hc_attn_fn_broadcast"]),
        rope=rope,
        engram_layers=engram_layers,
        token_map=to_host(top["model.engram_hash.token_map"]),
        sinks=sinks,
        only=[k for k in spec.weight_shapes() if k not in spec.per_layer],
    )
    for name in spec.per_layer:
        if name not in expert_names:  # expert-TP blobs (``expert_tp``)
            continue
        out[name] = [weights.layers[i][ROUTED + expert_names[name]] for i in range(n)]
    return out
