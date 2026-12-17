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
"""Offline text-only embedding inference for google/embeddinggemma-2 on TPU.

Note: Use bfloat16 or float32 only — float16 activations exceed FP16 dynamic
range and cause NaNs / silent degradation on EmbeddingGemma-2.

Example:
  python examples/embeddinggemma2_vllm_embedding.py \
    --model google/embeddinggemma-2 \
    --tensor-parallel-size 1 \
    --verify-accuracy
"""

import multiprocessing as mp

import numpy as np
import torch
from vllm import LLM
from vllm.utils.argparse_utils import FlexibleArgumentParser

# Official EmbeddingGemma-2 prompt prefixes (from config_sentence_transformers.json).
QUERY_PREFIX = "task: search result | query: "
DOCUMENT_PREFIX = "title: none | text: "
MRL_DIMS = (768, 512, 256, 128)


def truncate_and_normalize(emb: np.ndarray, dim: int) -> np.ndarray:
    """Apply Matryoshka (MRL) truncation to `dim` and re-L2-normalize."""
    sliced = emb[:dim].astype(np.float32, copy=False)
    norm = float(np.linalg.norm(sliced))
    return sliced / norm if norm > 0.0 else sliced


def parse_args():
    parser = FlexibleArgumentParser(
        description="google/embeddinggemma-2 Text-Only Embedding Inference on TPU"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="google/embeddinggemma-2",
        help="HF model ID or local checkpoint path.",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        "-tp",
        type=int,
        default=1,
        help="TP degree (<= 4; 1 is recommended for 270M text backbone).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=8192,
        help="Max context length (default: 8192, EmbeddingGemma-2 trained window).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float32"],
        help="Model precision (bfloat16 or float32 only; never float16).",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        default=False,
        help="Run in eager mode instead of torch.compile.",
    )
    parser.add_argument(
        "--verify-accuracy",
        action="store_true",
        default=False,
        help="Verify cosine similarity against HF transformers CPU BF16 reference.",
    )
    return parser.parse_args()


def _run_hf_cpu_reference(model_name: str, prompts: list[str], return_dict) -> None:
    """Compute HF transformers BF16 mean-pooled L2-normalized reference embeddings."""
    try:
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name, dtype=torch.bfloat16).to("cpu")
        model.eval()

        refs: list[np.ndarray] = []
        with torch.no_grad():
            for prompt in prompts:
                inputs = tokenizer(prompt, return_tensors="pt")
                outputs = model(**inputs)
                emb = outputs.last_hidden_state[0].float().mean(dim=0).cpu().numpy()
                refs.append(truncate_and_normalize(emb, emb.shape[0]))
        return_dict["cpu_embs"] = refs
    except Exception as exc:
        return_dict["error"] = str(exc)


def main() -> None:
    args = parse_args()
    prompts = [
        f"{QUERY_PREFIX}Which planet is known as the Red Planet?",
        (
            f"{DOCUMENT_PREFIX}Mars is often called the Red Planet due to "
            "iron oxide on its surface."
        ),
        (
            f"{DOCUMENT_PREFIX}Venus is the second planet from the Sun and "
            "has a dense atmosphere."
        ),
    ]

    llm = LLM(
        model=args.model,
        runner="pooling",
        dtype=args.dtype,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager,
        limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0},
    )
    outputs = llm.embed(prompts)
    tpu_embs = [np.asarray(o.outputs.embedding, dtype=np.float32) for o in outputs]

    print(f"Generated {len(tpu_embs)} embeddings of dim {tpu_embs[0].shape[0]}.")
    for dim in MRL_DIMS:
        q = truncate_and_normalize(tpu_embs[0], dim)
        d_mars = truncate_and_normalize(tpu_embs[1], dim)
        d_venus = truncate_and_normalize(tpu_embs[2], dim)
        print(
            f"MRL {dim:3d}d cosine(query, mars)={float(np.dot(q, d_mars)):.4f}, "
            f"cosine(query, venus)={float(np.dot(q, d_venus)):.4f}"
        )

    if args.verify_accuracy:
        ctx = mp.get_context("spawn")
        with ctx.Manager() as manager:
            ret = manager.dict()
            proc = ctx.Process(
                target=_run_hf_cpu_reference, args=(args.model, prompts, ret)
            )
            proc.start()
            proc.join()
            if "error" in ret:
                raise RuntimeError(f"HF CPU reference failed: {ret['error']}")
            cpu_embs = list(ret["cpu_embs"])
        for idx, (ref, got) in enumerate(zip(cpu_embs, tpu_embs)):
            got_norm = truncate_and_normalize(got, got.shape[0])
            cos = float(np.dot(ref, got_norm))
            print(f"Prompt {idx}: HF BF16 vs TPU vLLM cosine_sim={cos:.6f}")
            assert cos >= 0.999, f"Prompt {idx} cosine_sim {cos:.6f} < 0.999"


if __name__ == "__main__":
    main()
