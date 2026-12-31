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
"""Write a text-only GLM Loop config for offline dummy loading.

This synthetic fixture follows GlmLoopTextConfig and the public GLM Loop
layout test. It contains no weights, tokenizer or checkpoint metadata.
Use --load-format dummy --skip-tokenizer-init and integer token IDs.
Pass --mode pp4 or --mode mtp5 to scale routed experts proportionally to
the 4-chip EP size so per-device expert load matches multihost serving.
"""

import argparse
import json
from pathlib import Path
from typing import Any

_CYCLES = 2
_DENSE = 3
_MTP_ORIGINAL = 78
_FULL_EXPERTS = 256
# Pair each 4-chip topology's EP size with the full multihost EP size so
# E / EP (experts per logical device) and tokens per expert stay invariant:
# pp4 (EP2 vs EP4 -> 128 experts, 64/device),
# mtp5 (EP8 vs EP32 -> 64 experts, 8/device).
_MODE_EP = {
    "pp4": (2, 4),
    "mtp5": (8, 32),
}


def _routed_experts(mode: str | None) -> int:
    if mode is None:
        return _FULL_EXPERTS
    if mode not in _MODE_EP:
        raise ValueError(
            f"Unsupported 4-chip calibration mode {mode!r}; "
            f"expected one of {sorted(_MODE_EP)}"
        )
    strip_ep, full_ep = _MODE_EP[mode]
    return _FULL_EXPERTS * strip_ep // full_ep


def _regions(full: bool) -> tuple[range, range, range]:
    if full:
        return range(26), range(26, 54), range(54, 78)
    return range(4), range(26, 32), range(54, 56)


def build_layer_map(*, full: bool = False) -> dict[str, Any]:
    """Keep checkpoint numbering separate from repeated execution slots."""
    prelude, loop, coda = _regions(full)
    original = (*prelude, *loop, *coda)
    schedule = [*prelude, *(list(loop) * _CYCLES), *coda]
    return {
        "physical_to_original": list(original),
        "effective_to_physical": [original.index(i) for i in schedule],
        "mtp_physical": len(original),
        "mtp_original": _MTP_ORIGINAL,
    }


def build_config(*, full: bool = False, mode: str | None = None) -> dict[str, Any]:
    """Return physical layers only. Route A expands aliases and FP8 exclusions."""
    if full and mode is not None:
        raise ValueError("--full cannot be combined with 4-chip calibration --mode")
    prelude, loop, coda = _regions(full)
    original = (*prelude, *loop, *coda)
    layers = len(original)
    # Use original layer numbers. Renumbering first would move the Loop
    # indexer anchors and miss the cross-stage dependency on layer 26.
    indexers = [
        "full" if i < _DENSE or (i - 2) % 4 == 0 else "shared" for i in original
    ]
    ignored = [
        "lm_head",
        "model.embed_tokens",
        *(f"model.loop_damp_gates.{i}" for i in range(_CYCLES)),
        *(f"model.layers.{i}.mlp.gate" for i in range(_DENSE, layers + 1)),
        f"model.layers.{layers}.eh_proj",
        f"model.layers.{layers}.head",
    ]
    return {
        "model_type": "glm_loop_text",
        "architectures": ["GlmLoopForCausalLM"],
        "dtype": "bfloat16",
        "vocab_size": 154880,
        "hidden_size": 6144,
        "intermediate_size": 12288,
        "moe_intermediate_size": 2048,
        "num_hidden_layers": layers,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "q_lora_rank": 2048,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "n_shared_experts": 1,
        "n_routed_experts": _routed_experts(mode),
        "num_experts_per_tok": 8,
        "first_k_dense_replace": _DENSE,
        "mlp_layer_types": ["dense"] * _DENSE + ["sparse"] * (layers - _DENSE),
        "layer_types": ["indexed_attention"] * layers,
        "max_position_embeddings": 1048576,
        "rope_parameters": {"rope_type": "default", "rope_theta": 8000000},
        "index_topk": 2048,
        "index_head_dim": 128,
        "index_n_heads": 32,
        "indexer_types": indexers,
        "loop_prelude_layers": len(prelude),
        "loop_layers": len(loop),
        "loop_cycles": _CYCLES,
        "loop_coda_layers": len(coda),
        "loop_swa_window": 128,
        "num_nextn_predict_layers": 1,
        "index_share_for_mtp_iteration": True,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
            "ignored_layers": ignored,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--full", action="store_true", help="Generate all 78 physical layers"
    )
    target.add_argument(
        "--mode",
        choices=tuple(_MODE_EP),
        help=(
            "Calibrate routed expert count for a 4-chip topology "
            "(pp4: 128 experts for EP2; mtp5: 64 experts for EP8)"
        ),
    )
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error(f"expected an empty output directory: {output}")
    for name, data in (
        ("layer_map", build_layer_map(full=args.full)),
        ("config", build_config(full=args.full, mode=args.mode)),
    ):
        with (output / f"{name}.json").open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
