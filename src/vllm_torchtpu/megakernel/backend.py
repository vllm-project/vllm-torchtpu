# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Selecting the megakernel backend from vLLM's configuration::

    --load-format megakernel \\
    --model-loader-extra-config '{"presharded": "/path/to/kimi-k3-tp32"}'

``presharded`` is the program's TP32 pre-shard directory. A KV producer runs
the prefill program, a KV consumer the decode program, and an engine without a
KV transfer config both on one engine (``aggregate``); the worker then builds
``MegakernelModelRunner`` and loads the weightless model through
``megakernel.loader``. Cheap to import: the platform and the scheduler
patches call it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

LOAD_FORMAT = "megakernel"
# Model architectures with a megakernel program.
K31_ARCHITECTURE = "KimiK31ForConditionalGeneration"
ARCHITECTURES = (
    "KimiK3ForConditionalGeneration",
    K31_ARCHITECTURE,
    "KimiLinearForCausalLM",
)
# --model-loader-extra-config keys, by role.
_LOADER_KEYS = {
    "prefill": {
        "presharded",
        "draft",
        "synthetic_indexer",
        "indexer_seed",
        "prefill_moe_v2",
        "prefill_moe_v2_preexpand_scales",
        "draft_kv_cache_dtype",
    },
    "decode": {
        "presharded",
        "attention_dp",
        "draft_attention_dp",
        "shared_blocks",
        "routed_expert_fp8_activations",
        "routed_expert_replica_shapes",
        "routed_expert_narrow_shapes",
        "synthetic_acceptance_lengths",
        "synthetic_indexer",
        "indexer_seed",
    },
    "aggregate": {
        "presharded",
        "synthetic_acceptance_lengths",
        "synthetic_indexer",
        "indexer_seed",
    },
}


def role(vllm_config: Any) -> str | None:
    """``"prefill"``, ``"decode"`` or ``"aggregate"`` (no KV transfer config:
    both programs on one engine) when the backend is selected
    (``--load-format megakernel``), else None. Raises on a configuration the
    backend can't serve."""
    load_config = getattr(vllm_config, "load_config", None)
    if getattr(load_config, "load_format", None) != LOAD_FORMAT:
        return None
    kv = getattr(vllm_config, "kv_transfer_config", None)
    if kv is not None and kv.is_kv_producer == kv.is_kv_consumer:
        raise ValueError(
            "the megakernel backend serves one role of a P/D pair "
            "(a KV transfer config with kv_role kv_producer or kv_consumer) "
            "or both on one engine (no KV transfer config)"
        )
    model_config = getattr(vllm_config, "model_config", None)
    architectures = (
        getattr(getattr(model_config, "hf_config", None), "architectures", None) or []
    )
    if model_config is not None and not any(a in ARCHITECTURES for a in architectures):
        raise ValueError(
            f"no megakernel program for {architectures}; "
            f"supported: {list(ARCHITECTURES)}"
        )
    if kv is None:
        selected = "aggregate"
    else:
        selected = "prefill" if kv.is_kv_producer else "decode"
    _loader_config(vllm_config, selected)
    return selected


def _loader_config(vllm_config: Any, selected: str) -> dict:
    """The validated ``--model-loader-extra-config`` of role ``selected``."""
    value = vllm_config.load_config.model_loader_extra_config or {}
    if not isinstance(value, dict):
        raise ValueError(
            "--load-format megakernel takes --model-loader-extra-config as a "
            'dict, e.g. {"presharded": "<dir>"}'
        )
    unknown = set(value) - _LOADER_KEYS[selected]
    if unknown:
        hint = (
            " (the decoder drafts with --speculative-config's model and imports "
            "the prefill's rings whenever that is DSpark)"
            if "draft" in unknown
            else ""
        )
        raise ValueError(
            f"--model-loader-extra-config for the megakernel {selected} role "
            f"takes {sorted(_LOADER_KEYS[selected])}, not {sorted(unknown)}{hint}"
        )
    if not value.get("presharded"):
        raise ValueError(
            "--load-format megakernel needs --model-loader-extra-config "
            '\'{"presharded": "<dir>"}\': the TP32 pre-shard directory '
            "(e.g. /path/to/kimi-k3-tp32)"
        )
    return value


def presharded(vllm_config: Any) -> Path:
    selected = role(vllm_config)
    if selected is None:
        raise ValueError("the megakernel backend is not selected (--load-format)")
    return Path(_loader_config(vllm_config, selected)["presharded"])


def draft(vllm_config: Any) -> Path | None:
    """The DSpark speculator checkpoint whose ring the prefill role computes
    (``draft`` in its loader config; None on the decode role)."""
    if role(vllm_config) != "prefill":
        return None
    path = _loader_config(vllm_config, "prefill").get("draft")
    return Path(path) if path else None


def mla_draft(vllm_config: Any) -> Path | None:
    """The MLA DSpark draft checkpoint (``model_type`` ``k3_dspark``,
    ``Inferact/Kimi-K3-DSpark``) of either role -- the prefill's ``draft``,
    the decoder's speculative model -- or None. Its latent layers are KV cache
    layers of both roles (``megakernel.runner``), so the transfer carries them."""
    import json

    selected = role(vllm_config)
    if selected == "prefill":
        path = draft(vllm_config)
    elif selected in ("decode", "aggregate"):
        spec = vllm_config.speculative_config
        path = (
            Path(str(spec.model))
            if spec is not None and spec.method == "dspark" and spec.model
            else None
        )
    else:
        return None
    if path is None or not (path / "config.json").is_file():
        return None
    config = json.loads((path / "config.json").read_text())
    return path if config.get("model_type") == "k3_dspark" else None


def attention_dp(vllm_config: Any) -> int:
    """The decoder's attention data parallelism (``attention_dp`` in the
    decode role's loader config, default 1): the decode role then runs
    ``--decode-context-parallel-size`` TP / attention_dp."""
    if role(vllm_config) != "decode":
        return 1
    return int(_loader_config(vllm_config, "decode").get("attention_dp", 1))


def draft_attention_dp(vllm_config: Any) -> int | None:
    """The GQA DSpark draft's attention data parallelism (``draft_attention_dp``
    in the decode role's loader config): 2 drafts each DP group's requests at
    TP16 in one call for both groups (``kimi_k3.kernels.dspark_dp2``, greedy
    drafts only), 1 at TP32 over all ranks. It is 1 or the decoder's
    ``attention_dp``; None (unset) takes ``attention_dp``, or 1 with block
    verification. The MLA draft ignores it."""
    if role(vllm_config) != "decode":
        return None
    value = _loader_config(vllm_config, "decode").get("draft_attention_dp")
    if value is None:
        return None
    dp = attention_dp(vllm_config)
    if int(value) not in (1, dp):
        raise ValueError(
            f"draft_attention_dp={value}: the draft runs at attention DP 1 or the "
            f"decoder's attention_dp ({dp})"
        )
    return int(value)


def routed_expert_fp8_activations(vllm_config: Any) -> bool:
    """Whether the decoder runs its routed experts with the new routed expert
    stream, which quantizes activations to FP8 per row
    (``routed_expert_fp8_activations`` in the decode role's loader config,
    default on). Off falls back to Kimi's expert loop over the native layout.
    The aggregate engine always keeps Kimi's loop, so only the decode role takes
    the key."""
    if role(vllm_config) != "decode":
        return True
    return bool(
        _loader_config(vllm_config, "decode").get("routed_expert_fp8_activations", True)
    )


def prefill_moe_v2_preexpand_scales(vllm_config: Any) -> bool:
    """Whether the v2 prefill MoE loads its block scales pre-expanded to u32 (loader config key ``prefill_moe_v2_preexpand_scales``, default off: the checkpoint's u8
    exponents, expanded in the kernel; on: 4x the scale bytes, about +8 GiB a stage, and faster layers)."""
    if role(vllm_config) != "prefill":
        return False
    return bool(
        _loader_config(vllm_config, "prefill").get(
            "prefill_moe_v2_preexpand_scales", False
        )
    )


def prefill_moe_v2(vllm_config: Any) -> bool:
    """The prefill role's v2 prefill MoE (explicit-MXU expert loops; loader config key ``prefill_moe_v2``, default off)."""
    if role(vllm_config) != "prefill":
        return False
    return bool(_loader_config(vllm_config, "prefill").get("prefill_moe_v2", False))


def routed_expert_replica_shapes(vllm_config: Any) -> tuple[tuple[int, int], ...]:
    """The attention DP2 verify shapes (requests, rows per sequence) at which
    Kimi-K3.1's decoder runs data-free hot-expert replicas
    (``routed_expert_replica_shapes`` in the decode role's loader config, e.g.
    ``[[32, 4], [16, 4]]``; default none; ``kimi_k3.kernels.expert_replicas``).
    The replicas hold 6.09 GiB more weights a device."""
    if role(vllm_config) != "decode":
        return ()
    value = _loader_config(vllm_config, "decode").get(
        "routed_expert_replica_shapes", ()
    )
    shapes = tuple((int(requests), int(rows)) for requests, rows in value)
    if shapes and attention_dp(vllm_config) != 2:
        raise ValueError("routed_expert_replica_shapes needs attention_dp 2")
    return shapes


# Narrow passes run by default at these attention DP2 verify shapes.
DEFAULT_NARROW_SHAPES = ((32, 4), (24, 4), (16, 4))


def routed_expert_narrow_shapes(vllm_config: Any) -> tuple[tuple[int, int], ...]:
    """The attention DP2 verify shapes (requests, rows per sequence) at which the
    routed expert stream runs a visit of one or two rows as one narrow pass
    (``routed_expert_narrow_shapes`` in the decode role's loader config, e.g.
    ``[[32, 4], [16, 4]]``; ``kimi_k3.kernels.routed_expert_stream``). Without
    the key, an attention DP2 decoder on the routed stream takes
    DEFAULT_NARROW_SHAPES; ``[]`` turns narrow passes off. Its f32 block sums are
    reassociated."""
    if role(vllm_config) != "decode":
        return ()
    value = _loader_config(vllm_config, "decode").get("routed_expert_narrow_shapes")
    if value is None:
        on = attention_dp(vllm_config) == 2 and routed_expert_fp8_activations(
            vllm_config
        )
        return DEFAULT_NARROW_SHAPES if on else ()
    shapes = tuple((int(requests), int(rows)) for requests, rows in value)
    if shapes and attention_dp(vllm_config) != 2:
        raise ValueError("routed_expert_narrow_shapes needs attention_dp 2")
    return shapes


def shared_blocks(vllm_config: Any) -> int | None:
    """The decode role's shared KV block region under attention DP
    (``shared_blocks`` in its loader config; None: the default size,
    ``megakernel.dp_blocks``)."""
    if role(vllm_config) != "decode":
        return None
    value = _loader_config(vllm_config, "decode").get("shared_blocks")
    return None if value is None else int(value)


def synthetic_acceptance_lengths(vllm_config: Any) -> dict[int, float] | None:
    """The decoder's synthetic mean acceptance length per draft width
    (``synthetic_acceptance_lengths`` in its loader config, e.g.
    ``{"3": 2.87, "7": 3.78}``; None: vLLM's one rate vector, truncated to
    each width)."""
    selected = role(vllm_config)
    if selected not in ("decode", "aggregate"):
        return None
    value = _loader_config(vllm_config, selected).get("synthetic_acceptance_lengths")
    if value is None:
        return None
    if not isinstance(value, dict) or not value:
        raise ValueError(
            "synthetic_acceptance_lengths maps draft widths to mean acceptance "
            'lengths, e.g. {"3": 2.87, "7": 3.78}'
        )
    return {int(width): float(length) for width, length in value.items()}


def synthetic_indexer(vllm_config: Any) -> tuple[str, int] | None:
    """Kimi-K3.1's synthetic indexer weights ``(mode, seed)`` (loader keys
    ``synthetic_indexer`` and ``indexer_seed``; None when not given)."""
    selected = role(vllm_config)
    if selected is None:
        return None
    value = _loader_config(vllm_config, selected)
    mode = value.get("synthetic_indexer")
    if mode is None:
        if "indexer_seed" in value:
            raise ValueError("indexer_seed needs synthetic_indexer")
        return None
    from vllm_torchtpu.megakernel.kimi_k3.dsa import SYNTHETIC_INDEXERS

    if mode not in SYNTHETIC_INDEXERS:
        raise ValueError(
            f"synthetic indexer {mode!r} is not one of {SYNTHETIC_INDEXERS}"
        )
    return str(mode), int(value.get("indexer_seed", 0))


FP8_CACHE_DTYPES = ("fp8", "fp8_e4m3", "float8_e4m3fn")


def draft_ring_fp8(vllm_config: Any) -> bool:
    """Whether the DSpark draft's KV ring is FP8 (``kernels.dspark``'s FP8
    ring: E4M3 values with per-token K and V scales). The decoder and the
    aggregate engine take it from ``kv_cache_dtype`` in --speculative-config,
    the prefill from ``draft_kv_cache_dtype`` in its loader config; unset is
    BF16 (the draft does not inherit --kv-cache-dtype). The peers' layout
    fingerprints differ unless both agree."""
    selected = role(vllm_config)
    if selected == "prefill":
        value = _loader_config(vllm_config, "prefill").get("draft_kv_cache_dtype")
    elif selected in ("decode", "aggregate"):
        spec = vllm_config.speculative_config
        value = getattr(spec, "kv_cache_dtype", None) if spec is not None else None
    else:
        return False
    if value is None or str(value) in ("auto", "bfloat16", "bf16"):
        return False
    if str(value) not in FP8_CACHE_DTYPES:
        raise ValueError(
            f"DSpark draft KV cache dtype {value!r}: the ring is bfloat16 or fp8"
        )
    if not draft_ring_rows(vllm_config):
        raise ValueError(
            "an fp8 draft KV cache needs the DSpark ring draft (the prefill's "
            "draft, or --speculative-config method dspark with the ring draft)"
        )
    return True


def draft_ring_rows(vllm_config: Any) -> int:
    """KDA state-block rows the KV transfer carries for the DSpark draft ring
    (0 without one): on the prefill role when it computes rings (``draft``),
    on the decode role when it speculates with DSpark. The peers' pool
    manifests, and so their layout fingerprints, differ unless both agree."""
    selected = role(vllm_config)
    if selected == "prefill":
        carries = draft(vllm_config) is not None
    elif selected in ("decode", "aggregate"):
        spec = vllm_config.speculative_config
        carries = spec is not None and spec.method == "dspark"
    else:
        return 0
    if not carries or mla_draft(vllm_config) is not None:
        return 0  # (the MLA draft's context is in its own KV cache layers)
    from vllm_torchtpu.megakernel.kimi_k3.layout import LAYOUT

    return LAYOUT.region("draft").rows


def ring_pool_slots(vllm_config: Any) -> int:
    """DSpark ring slots the transfer carries in the pool of the last MLA
    layer (``kimi_k3.layout.ring_pool_slots``): those of the ring layers before
    the prefill's last pipeline stage (PP8: 9; 0 for PP4, a prefill without
    a pipeline, or no ring). The decode takes the producer's stage count
    from ``TPU_RAIDEN_TRANSFER_PARALLELISM`` (8 source units per stage).
    Imports no kernel module (the kernel config is not installed yet)."""
    if not draft_ring_rows(vllm_config):
        return 0
    stages = int(vllm_config.parallel_config.pipeline_parallel_size)
    if role(vllm_config) == "decode":
        from vllm_torchtpu import envs as tpu_envs

        units = int(tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM)
        stages = units // 8 if units % 8 == 0 else 1
    from vllm_torchtpu.megakernel.kimi_k3 import layout

    return layout.stage_ring_pool_slots(stages)


def packed_kda_states(vllm_config: Any) -> bool:
    """Whether each pool's third KDA state packs into its partners' blocks
    (pools.kda_state_segments). The states stay unpacked with a BF16 KV cache
    and a DSpark ring draft (the ring does not fit, pools.ring_sites), and
    when a PP8 prefill's ring keeps slots in the KDA blocks' draft rows
    (:func:`ring_pool_slots`)."""
    if (
        role(vllm_config) is None
        or vllm_config.model_config.architecture != K31_ARCHITECTURE
    ):
        return False
    if ring_pool_slots(vllm_config):
        return False
    fp8 = str(vllm_config.cache_config.cache_dtype).startswith("fp8")
    return fp8 or not draft_ring_rows(vllm_config)


def ring_sites(vllm_config: Any):
    """Where the KV transfer finds the DSpark ring outside the KDA blocks'
    draft rows (``pool_manifest.KimiRingSites``): a PP8 prefill's slots in the
    last MLA layer's pool, or with packed KDA states the whole ring; None
    otherwise."""
    slots = ring_pool_slots(vllm_config)
    packed = (
        not slots
        and packed_kda_states(vllm_config)
        and bool(draft_ring_rows(vllm_config))
    )
    if not slots and not packed:
        return None
    from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
        KimiRingSites,
    )

    if packed:
        from vllm_torchtpu.megakernel.kimi_k3 import pools

        dtype = vllm_config.cache_config.cache_dtype
        page = pools.index_cache_rows(pools.cache_layout(dtype).tokens_per_block, dtype)
        return KimiRingSites(
            pool_layer=pools.LAYOUT.attention_layers[-1],
            pool_rows=pools.RING_POOL_ROWS,
            index_layers=tuple(
                pools.LAYOUT.attention_layers[m] for m in pools.RING_INDEX_SLOTS
            ),
            index_rows=pools.ring_index_rows(page),
        )
    from vllm_torchtpu.megakernel.kimi_k3 import layout

    kda = layout.LAYOUT.state_layers
    held = kda[len(kda) - (layout.RING_STATE_LAYERS - slots) :]
    return KimiRingSites(
        pool_layer=layout.RING_POOL_LAYER,
        pool_rows=layout.ring_pool_rows(slots),
        block_layers=tuple(held[: len(layout.ring_pool_pages(slots))]),
    )


def capabilities(vllm_config: Any):
    """The selected program's :class:`Capabilities` (None: backend not
    selected). Raises on a pipeline the program cannot be a stage of."""
    if role(vllm_config) is None:
        return None
    from vllm_torchtpu.megakernel.config import MegakernelEngineConfig
    from vllm_torchtpu.megakernel.kimi_k3 import program

    selected = program.capabilities(
        MegakernelEngineConfig.from_vllm_config(vllm_config)
    )
    pipeline = vllm_config.parallel_config.pipeline_parallel_size > 1
    if pipeline and not selected.pipeline:
        raise ValueError(
            "this megakernel program does not run as a pipeline stage; "
            "use --pipeline-parallel-size 1"
        )
    return selected
