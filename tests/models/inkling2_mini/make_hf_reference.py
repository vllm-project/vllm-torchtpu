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
"""Writes hf_reference.pt: transformers' Inkling2Loop on the tiny checkpoint.

Needs a transformers with ``models/inkling2_loop`` (newer than the repo's
pin), so it is a script, not a test:

    python tests/models/inkling2_mini/make_hf_reference.py

It saves the tiny checkpoint of ``reference_checkpoint`` (quantized experts,
which transformers' loader dequantizes) under its released names, loads it
with ``Inkling2LoopForCausalLM.from_pretrained`` (so transformers' own
checkpoint conversion maps the names) in bf16 with eager attention, and
records the final hidden states, logits, and the output and expert choices of
every layer visit of one prompt.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

sys.path.insert(0, str(Path(__file__).parent))
import reference_checkpoint as ref  # noqa: E402

PROMPT_LENGTH = 24
OUT = Path(__file__).parent / "hf_reference.pt"


def hf_config() -> Inkling2LoopTextConfig:
    c = ref.TINY_TEXT_CONFIG
    loop = c["loop_config"]
    return Inkling2LoopTextConfig(
        architectures=["Inkling2LoopForCausalLM"],
        vocab_size=c["vocab_size"],
        unpadded_vocab_size=c["unpadded_vocab_size"],
        hidden_size=c["hidden_size"],
        num_hidden_layers=c["num_hidden_layers"],
        num_attention_heads=c["num_attention_heads"],
        num_key_value_heads=c["num_key_value_heads"],
        head_dim=c["head_dim"],
        swa_num_attention_heads=c["swa_num_attention_heads"],
        swa_num_key_value_heads=c["swa_num_key_value_heads"],
        swa_head_dim=c["swa_head_dim"],
        sliding_window_size=c["sliding_window_size"],
        d_rel=c["d_rel"],
        rel_extent=c["rel_extent"],
        log_scaling_n_floor=c["log_scaling_n_floor"],
        log_scaling_alpha=c["log_scaling_alpha"],
        layer_types=[
            "hybrid_sliding" if i in c["local_layer_ids"] else "hybrid"
            for i in range(c["num_hidden_layers"])
        ],
        rms_norm_eps=c["rms_norm_eps"],
        conv_kernel_size=c["sconv_kernel_size"],
        moe_intermediate_size=c["intermediate_size"],
        n_routed_experts=c["n_routed_experts"],
        num_experts_per_tok=c["num_experts_per_tok"],
        route_scale=c["route_scale"],
        qk_l2_clip_threshold=c["qk_l2_clip_threshold"],
        rel_l2_clip_threshold=c["rel_l2_clip_threshold"],
        n_layers_per_attn_res_block=c["n_layers_per_attn_res_block"],
        mlp_gate_softcap=c["mlp_gate_softcap"],
        mlp_up_softcap=c["mlp_up_softcap"],
        final_logit_softcapping=c["final_logit_softcapping"],
        loop_layer_index_start=loop["core_start"],
        loop_layer_index_end=loop["core_end"],
        loop_num_passes=loop["num_passes"],
        loop_gate_rank=loop["gate_rank"],
        dtype="bfloat16",
    )


def main() -> None:
    tensors = ref.make_checkpoint()
    with tempfile.TemporaryDirectory() as tmp:
        hf_config().save_pretrained(tmp)
        save_file(tensors, f"{tmp}/model.safetensors")
        model, info = Inkling2LoopForCausalLM.from_pretrained(
            tmp,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            output_loading_info=True,
        )
    unloaded = {k: v for k, v in info.items() if v and k != "error_msgs"}
    assert not unloaded and not info.get("error_msgs"), info
    gen = torch.Generator().manual_seed(ref.SEED)
    input_ids = torch.randint(
        0, ref.TINY_TEXT_CONFIG["unpadded_vocab_size"], (PROMPT_LENGTH,), generator=gen
    )
    routes, margins = [], []

    def record_route(router, args, out):
        router_logits, _, indices = out
        scores = torch.sigmoid(router_logits.float()) + router.e_score_correction_bias
        top = scores.topk(router.top_k + 1, dim=-1).values
        routes.append(indices.sort(-1).values)
        margins.append(top[:, -2] - top[:, -1])

    visit_outputs = []
    for layer in model.model.layers:
        layer.mlp.gate.register_forward_hook(record_route)
        layer.register_forward_hook(lambda _, args, out: visit_outputs.append(out[0]))
    with torch.no_grad():
        hidden_states = model.eval().model(input_ids[None]).last_hidden_state
        logits = model.logit_softcap(model.lm_head(hidden_states).float())
    torch.save(
        {
            "checkpoint_digest": ref.digest(tensors),
            "input_ids": input_ids,
            "hidden_states": hidden_states[0].clone(),
            "logits": logits[0].clone(),
            # Per layer visit, in execution order: the experts each token
            # picked, and how far the k-th pick's biased score was ahead of
            # the next one.
            "routes": torch.stack(routes),
            "route_margins": torch.stack(margins),
            # The output of every layer visit, in execution order.
            "visit_outputs": torch.stack(visit_outputs),
        },
        OUT,
    )
    print(f"wrote {OUT} ({len(routes)} layer visits)")


if __name__ == "__main__":
    main()
