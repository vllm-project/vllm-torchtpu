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
"""Writes hf_reference.pt: transformers' Inkling on the tiny checkpoint.

Needs transformers >= 5.27 (its router runs in fp32 and rounds the routing
weights to bf16; the repo's pin does neither), so it is a script, not a test:

    python tests/models/inkling/make_hf_reference.py

It saves the tiny checkpoint of ``reference_checkpoint`` (experts decoded to
bf16, as transformers loads them unquantized) under its released names,
loads it with ``InklingForConditionalGeneration.from_pretrained`` (so
transformers' own checkpoint conversion maps the names and de-interleaves
w13) in bf16 with eager attention, and records the final hidden states,
logits and expert choices of one prompt.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import InklingForConditionalGeneration

sys.path.insert(0, str(Path(__file__).parent))
import reference_checkpoint as ref  # noqa: E402

PROMPT_LENGTH = 24
OUT = Path(__file__).parent / "hf_reference.pt"


def main() -> None:
    tensors = ref.make_checkpoint()
    config = {
        "architectures": ["InklingForConditionalGeneration"],
        "model_type": "inkling_mm_model",
        "text_config": ref.TINY_TEXT_CONFIG,
        # Towers the text path never runs, kept small.
        "vision_config": {"hidden_size": 16, "n_layers": 1, "num_attention_heads": 1},
        "audio_config": {"n_mel_bins": 2, "mel_vocab_size": 4},
        "torch_dtype": "bfloat16",
    }
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "config.json").write_text(json.dumps(config))
        save_file(ref.dequantized_experts(tensors), f"{tmp}/model.safetensors")
        model, info = InklingForConditionalGeneration.from_pretrained(
            tmp,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            output_loading_info=True,
        )
    missing = [
        k for k in info["missing_keys"] if "language_model" in k or "lm_head" in k
    ]
    assert not missing and not info["unexpected_keys"], info
    assert not info.get("error_msgs"), info
    text = model.model.language_model
    gen = torch.Generator().manual_seed(ref.SEED)
    input_ids = torch.randint(
        0, ref.TINY_TEXT_CONFIG["unpadded_vocab_size"], (PROMPT_LENGTH,), generator=gen
    )
    routes, margins = [], []

    def record_route(router, args, out):
        router_logits, _, indices, _ = out
        scores = torch.sigmoid(router_logits.float()) + router.e_score_correction_bias
        top = scores.topk(router.top_k + 1, dim=-1).values
        routes.append(indices.sort(-1).values)
        margins.append(top[:, -2] - top[:, -1])

    for layer in text.layers:
        if hasattr(layer.mlp, "gate"):
            layer.mlp.gate.register_forward_hook(record_route)
    with torch.no_grad():
        hidden_states = text(input_ids[None]).last_hidden_state
        logits = model(input_ids[None]).logits
    torch.save(
        {
            "checkpoint_digest": ref.digest(tensors),
            "input_ids": input_ids,
            "hidden_states": hidden_states[0].clone(),
            "logits": logits[0].clone(),
            # Per MoE layer: the experts each token picked, and how far the
            # k-th pick's biased score was ahead of the next one.
            "routes": torch.stack(routes[: len(routes) // 2]),
            "route_margins": torch.stack(margins[: len(margins) // 2]),
        },
        OUT,
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
