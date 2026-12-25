# inkling_2_small: thinkingmachines/Inkling-2-Small-MXFP8 on vllm-torchtpu

TPU model directory for
[`thinkingmachines/Inkling-2-Small-MXFP8`](https://huggingface.co/thinkingmachines/Inkling-2-Small-MXFP8)
(`Inkling2ForConditionalGeneration`, 594B total / 17B active, MXFP8 routed
experts), served text-only by `model.py:Inkling2ForConditionalGeneration`.

- **Support tier**: `Experimental`
- **Owners**: TBD
- **Tracking issue**: TBD

The model is the Inkling-2-Mini decoder of [`../inkling2_mini`](../inkling2_mini)
as a plain stack: each of the 48 layers is visited once (40 with a 1024-token
window, 8 global), with no loop messages. The ops, the expert loaders and the
per-layer caches are Mini's.

## Supported

The `default` variant ([variants.py](variants.py)) with the plans in
[plans.py](plans.py), each pinned by a snapshot under
`validation/plan_snapshots/`: TP16 + EP16 on a tpu7x `2x2x2` (16 devices: 3
of the 48 query heads, one of the 8 KV heads replicated over two ranks, and
24 of the 384 experts per device), bf16 activations, fp8 KV cache.

    vllm serve thinkingmachines/Inkling-2-Small-MXFP8 \
        --tensor-parallel-size 16 --enable-expert-parallel --kv-cache-dtype fp8 \
        --no-enable-prefix-caching --max-model-len 8192 \
        --max-num-batched-tokens 8192 --max-num-seqs 32

Unless `--compilation-config` gives `compile_sizes`, `TPUInkling2Config`
compiles the linear token buckets (`TPU_TOKEN_BUCKET_LINEAR`: 3072 to 8192
every 1024 at this budget) beside the power-of-two ladder, so a mixed step
holding one 4958-token prompt pads to 5120 rather than 8192. That is four more
backbone programs per rank to compile and keep in host memory at startup.
`TPU_TOKEN_BUCKET_LINEAR=0` does not turn them off for this model; pass
`--compilation-config '{"compile_sizes": [...]}'` to choose the buckets.

`TPUInkling2Config` also samples from the LM head's vocabulary shards
(`tpu_vocab_parallel_sampling: "all"`, `runner/distributed_sampling.py`)
unless `--additional-config` sets that key: a step whose requests ask for no
logprobs, grammar or penalties exchanges a few values per row across TP
instead of all-gathering the fp32 logits of the 201024-row vocabulary.
Greedy rows keep the exact argmax; temperature sampling keeps its
distribution but draws other noise than the full-logits sampler, so it picks
other tokens for the same seed. `--additional-config
'{"tpu_vocab_parallel_sampling": "off"}'` restores the full-logits sampler.

Unless `--additional-config` gives a `tpu_compile` section, `TPUInkling2Config`
also turns on `tpu_compile.fast_compiled_call`
(`../../compilation/fast_dispatch.py`): the runner's compiled helpers
(attention metadata, token substitution, sampling) are called through their
guard check instead of Dynamo's frame evaluation on every decode step. The
same compiled programs run, so outputs do not change.
`--additional-config '{"tpu_compile": {}}'` turns it off. The section is part
of the compile-cache key, so the first boot with it compiles cold.

The TP all-reduces of decode-sized activations (up to 32 rows: the
embedding, attention-output and MoE-output all-reduces of a decode step) run a
Pallas all-reduce (`../inkling2_mini/kernels/direct_all_reduce.py`, installed
by `../inkling2_mini/ops/all_reduce.py` through the runner's model all-reduce
hook); prefill chunks keep XLA's.

With ring-replicated experts, each EP group's replicated slots hold its
hottest experts, chosen at runtime from the routes counted on each rank's
token shard (`../inkling2_mini/expert_rebalance.py`): every 1024 forwards
(more once the layout settles) up to 4 experts per group and layer swap in,
their router rows, score bias and weights together. A step sums the same
experts in another order, so outputs can differ in the low bits from the
layout by expert id. It stays off with routed-experts capture, when the EP
group is not the TP group, and on dummy weights (whose replica rows are no
copies).

Each group also holds a copy of the last slot of the group half the ring
along (four groups at the served EP size; its partner), where the rebalancer
keeps the group's hottest expert. Prefill and
mixed steps first level each partner pair with that expert's routes, then run
the ring flow, so a group's hottest expert can shed work along two edges;
decode steps leave the copy idle. It costs one expert per layer of HBM
(~0.76 GB a rank at the served TP16).

The checkpoint's `config.json` declares an `fp8` stub; its real precisions are
in `hf_quant_config.json` (`quant_method: inkling2`), which
`TPUInkling2Config` loads and serves as `inkling2`. Do not pass
`--quantization`. Every routed expert is MXFP8 and runs W8A16 on the FP8 GMM
path, its values rescaled at load to one scale per output channel (exact but
for values that land among the e4m3 subnormals); every other weight is bf16
(the router bias and attention-residual queries fp32).

The fp8 KV cache is the serving standard this plan is measured under. With one
KV head per rank the backend pads K and V to the e4m3 packing, so a page holds
as many bytes as a bf16 one and fp8 saves no HBM at TP16. The attention kernel
keeps a page's tokens token-major in its first half (`cache_view`), so it
reads half a bf16 page's bytes; the cached K and V are rounded (unscaled
e4m3). `--kv-cache-dtype auto` serves bf16.

Not supported: images (the vision tower is not loaded), MTP / speculative
decoding (the bundled drafter is not loaded), prefix caching (the conv states
live in per-request runner slots), LoRA, pipeline or context parallelism,
prompt embeddings, EPLB.

## Layout

- `config.py`: `TPUInkling2Config`, the config hook (also imported by
  `register()`); `hf_config.py`: the HF config classes (`model_type:
  inkling2` / `inkling2_text`), registered by `models/vllm.register_models()`.
- `quant.py`: `TPUInkling2QuantConfig`, Mini's checkpoint format claimed for
  this architecture.
- `model.py`: the model class.

Experimental work lives in `experimental/`, which nothing outside it imports.
Select an experimental profile at launch, never with a new environment
variable:

    vllm serve thinkingmachines/Inkling-2-Small-MXFP8 --additional-config '{"model_plan": {"profile": "<name>"}}'

`experimental/variants.py` lists the variants of each slot and
`experimental/profiles.py` the profiles. Promote a profile by moving its
variants into `variants.py`, adding its plan to `plans.py` and committing the
plan's snapshot; `onboard check-model` must pass before review.
