# Qwen3.8-2.4T baseline harnesses

The baseline numbers and the commands that reproduce them are in
[`src/vllm_torchtpu/models/qwen3_5/README.md`](../../src/vllm_torchtpu/models/qwen3_5/README.md)
("Decode baseline" and "Prefill baseline"). This folder holds the harnesses
behind them, one per phase:

| Folder | Phase | Recipes |
| --- | --- | --- |
| [`decode/`](decode/README.md) | Decode: DP x TP4 engines, MTP, long contexts | `q38-decode-nvfp4`, `q38-decode-fp8` |
| [`prefill/`](prefill/README.md) | Long-context prefill: PP x PCP stages | `q38-prefill-nvfp4`, `q38-prefill-fp8` |

Both folders have the same layout and steps:

1. `make_mapdir.sh` builds the map dir of the phase's cdk recipes.
2. `cdk-recipes/recipes/` holds the recipes, laid out as in a
   cloud-devkit-recipes checkout: copy it into the checkout, then append
   `cdk-recipes/recipes-entries.yml` to the checkout's `recipes.yml`.
3. `cdk job create` runs a recipe with that map dir. Each phase's README has
   the exact commands and how to run the harness without cdk.
