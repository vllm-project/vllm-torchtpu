# NVIDIA Nemotron-3-Nano-30B-A3B (`nvidia_nemotron_3_nano_30b_a3b`)

TPU model directory for
[`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)
(`NemotronHForCausalLM`): 52 layers, of which 23 are Mamba-2 mixers, 23 are
MoE layers (128 non-gated relu2 experts, top-6 sigmoid routing, one shared
expert) and 6 are GQA attention layers without positional embedding.

- **Support tier**: `Experimental`

`register()` routes every `NemotronHForCausalLM` checkpoint here; only the one
above is tested. It also adds `patch.py`'s callback to the TPU patch registry
and registers `config.py`'s config hook, which runs vLLM's NemotronH hook and
then turns on the host-side `tpu_compile` dispatch options
(`fast_compiled_call`, `lean_aot_forward`, `direct_split_call`; see
`docs/user_guide/compilation_cache.md`), `tpu_cpu_pinning` (each worker
pinned to its chip's NUMA node after warmup), `tpu_serving_core` (each
worker's serving thread on a whole core of its own) and vocabulary-parallel
sampling (`tpu_vocab_parallel_sampling: "all"`,
`runner/distributed_sampling.py`) and
decode-only token buckets (`tpu_decode_only_buckets`,
`runner/decode_only_buckets.py`: the 16- and 32-token programs run pure-decode
steps only, so the Mamba-2 mixers run their decode kernel without the
prefill branch; a mixed step that small runs the 64-token program) with
`setdefault`, so a value passed in `--additional-config` still wins.

## How it runs

vLLM's own `NemotronHForCausalLM` builds on the TPU layers:

- Mamba-2 mixers: `VllmMambaMixer2` (`models/mamba/`).
- Routed experts: the unquantized GMM MoE path; gmm_v2 fuses the non-gated
  activation into the up projection (`NON_GATED_ACTS`).
- Attention: ragged paged attention (RPA v3), with the decode KV block capped
  at 6144 tokens and the mixed-stage query compute block at 128 tokens
  (`adapter/attention.py`).

`model.py` declares the float32 conv state the TPU Mamba-2 layer
allocates, and supplies the model's TP all-reduce (`adapter/all_reduce.py`):
on decode steps (at most `max_num_seqs` and 64 rows) each layer's all-reduce
is one Pallas call of the two-shot kernel in
`kernels/experimental/moe_tp_decode/all_reduce.py`, hidden padded to whole
lane tiles per rank. It sums in f32 in mesh order, so it is not bit-identical
to XLA's all-reduce. Larger steps keep vLLM's all-reduce.

`patch.py` installs `adapter/moe.py` when this architecture loads
(`platform_activation`, `model_load`): vLLM's `FusedMoEConfig` admits the
non-gated activation, the unquantized MoE method pads the up-only w13 as one
half, and the EP combine uses `kernels/ragged_gather_reduce_v2.py`, a copy of
the SparseCore kernel's config and wrapper that pads hidden sizes of an odd
lane-tile count (2688 = 21 x 128) to whole column partitions (2816), each
gathered as one chunk by an unrolled compute loop. The down projection's
output is allocated at that width, so the combine pads nothing.
Gated MoE layers, the only kind other models build, keep the shared path.
It also caps RPA v3's default decode KV block (`adapter/attention.py`) at
6144 tokens: the block is a static tile every decode request computes over in
full. Requests of up to 6144 tokens still run one block; longer ones loop over
blocks. The mixed stage computes queries 128 tokens at a time (the default is
256); a query row's arithmetic is the same either way.

Under EP with the EP group equal to the TP group (`tp8_ep8`), each rank also
keeps 1/8 of every routed expert, split on the intermediate dim in slices of
whole lane tiles (1856 padded to 8 x 256; `adapter/decode_experts.py`): steps
of 16, 32 or 64 tokens read that copy in one weight-streaming kernel
(`kernels/tp_decode_moe.py`), so every rank reads the same experts and returns
a partial sum the layer's TP all-reduce adds. Under EP alone a decode
step's MoE time on a rank is the number of its experts the step hits, which
differs per rank and per step, and the all-reduce waits for the busiest rank.
The copy is one more set of routed weights per rank;
`NEMOTRON_H_DECODE_TP_EXPERTS=0` turns it off. Once the decode all-reduce
has passed its start-up self-test, those layers' MoE runners take
`decode_experts.LayerForward`, which computes the shared expert from its
weights (`shared_expert`, the bf16 roundings of vLLM's module) instead of
calling vLLM's module: on steps whose all-reduce is the two-shot kernel, the
expert kernel itself computes the shared expert's partial while its first
weight copies are in flight, adds it to the scaled routed partial and
all-reduces the sum (`tp_decode_moe_all_reduce`), its barrier round issued at
entry beside the weight stream; the roundings and the f32 sum order of the
routed partial and the all-reduce are those of the separate ops.
On larger steps `LayerForward` reads the copy too, in the MoE layers
`decode_experts.HOT_EXPERTS` lists, for the three experts listed there (the
most-picked on the bench's prompts; `NEMOTRON_H_TP_HOT_EXPERTS=N` runs each
step's N most-picked in every layer instead, 0 turns it off): every rank runs
those experts on its slice densely over all tokens, beside the shared expert,
and the EP path skips their pairs. On random-token prompts single experts take
more of a layer's routed rows than an EP rank's mean share, which no placement
of whole experts can spread, and the EP rank holding one sets the layer's TP
all-reduce.

`adapter/` and `kernels/` are hashed into the TPU compile-cache key, so an edit
to the traced code there recompiles.

## Serving

```bash
vllm serve nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
    --tensor-parallel-size 8 --enable-expert-parallel \
    --no-enable-prefix-caching
```

Plan `tp8_ep8` (one tpu7x 2x2x1 host) is pinned in `plans.py` and
`validation/plan_snapshots/`. Limits are those of the TPU Mamba-2 layer:
no prefix caching, no speculative decoding, no context parallelism and no
unified KV block pool.

`expert_placement_tp8_ep8.json` is a static EP8 placement of the routed
experts for that plan, served with
`TPU_EXPERT_PLACEMENT=<path to the file>` (`layers/adapter/expert_placement.py`).
The router's expert popularity is skewed and differs per layer: on random-token
prompts (`vllm bench serve --dataset-name random`, ISL 4958) one expert takes
up to ~85% of a layer's tokens, and the checkpoint's contiguous blocks of 16
experts give one rank up to 2.7x the mean routed rows of an 8192-token step.
Every rank then waits for the busiest one in the TP all-reduce that closes the
layer. The table moves experts between ranks (a permutation, 16 per rank) to
balance the routed rows that 8192-token steps leave on the EP path once the
layers in `HOT_EXPERTS` run their hottest experts on the TP copy (above; steps
of 16, 32 or 64 tokens read the copy for every expert), fitted on the routing
of 48 random-token prompts (seeds 1 and 2): it is tuned to that benchmark
traffic and to the copy being on, and real text routes differently. Placement
moves experts between ranks; tokens select the same experts except on exact
top-k ties, and the routed outputs are summed in another order, so outputs are
not bit-identical to the unplaced model.

`experimental/` holds no experimental variant yet.
