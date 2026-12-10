# AgentX microbenchmark shapes

These are the decode and prefill shapes we use to benchmark megakernel step time for AgentX without running end to end. They were selected from past AgentX runs. They stand in for what serving spends its time on, so a kernel change can be judged at a few realistic batches instead of a one-hour run. Step time at these shapes does not replace an end-to-end run: it predicts it only as far as the real batches look like these.

## Bucketing

Serving runs compiled programs of fixed sizes, so every step falls into a bucket, and each shape below stands for one bucket:

- **Decode batch sizes.** A step runs in the next compiled batch size: at DCP32, 1, 2, 4, 8, 16; at attention DP2, 2, 4, 8, 16, 32 (Kimi-K3.1 with drafts also 24, 48 and 64), and without drafts also 64, 96, 128 (Kimi-K3.1 also 48 and 80). So 3 requests run in the 4-request program and 9-15 in the 16. At attention DP2 the bucket is the smallest size of at least 2 x the larger DP group's load, so imbalance between groups pads further.
- **Padded slots.** The spare rows still cost time: in the K3 submission runs they are 11% of request slots at c8, 18% at c16, 19% at c32, 21% at c48 with drafts and 20% at c72, as lower bounds at attention DP2. To time a real count inside a bucket, pass a smaller `--mix` with a larger `--compiled`.
- **Prefill windows.** A step packs new tokens into a compiled window of 512, 1,024, 2,048, 4,096 or 8,192 tokens, so a prompt's length decides its bucket. The prefill bench names the windows each case compiled.
- **Contexts.** Context length has no bucket in the program, apart from table width. Each batch's list is that batch's real spread, so do not replace a mix with one uniform context.

## Precision rules

Results at these shapes must follow these rules. They are the first-week rules for AgentX, and each may change later if the change is shown to pass the accuracy evaluations (KVV). Each value is a minimum: higher precision is always allowed.

| Component | Rule | Why |
|---|---|---|
| Linear projections, including indexer projections | Match the original model (BF16). Quantized projections, including MXFP8, are not allowed. | Quantizing them very likely hurts accuracy, and this has not been shown to pass KVV. |
| Shared experts | Match the original model (BF16). | Quantizing them hurts accuracy. |
| Routed expert weights | MXFP4 or NVFP4. | |
| Routed expert activations | A4W4 allowed: four-bit activations with four-bit weights. | |
| KDA recurrent cache | FP32. | A 16-bit KDA cache clearly hurts accuracy. |
| Convolution cache | Keep the original precision. | Probably needed, not settled. |
| Main attention KV cache | FP8 allowed. FP4 only if the native model weights include it. | FP4 for other models needs to pass KVV first. |
| Indexer cache | FP4 allowed. | |
| MoE dispatch | MX/NV-style quantization allowed. | |
| MoE combine | Match the original model (BF16). | |
| All-reduce, all-gather, reduce-scatter, or equivalent | Match the original model (BF16). | |
| Expert placement | No static EPLB. Dynamic EPLB is allowed. | |

## How the shapes were selected

- **Decode, B1 to B32.** From our Kimi K3 AgentX submission runs at c1, c4, c8, c16, c32 and c48. A request counts as decoding from its first to its last token, with context equal to its input plus the part of its output done so far. For the seconds when B requests were decoding, the sorted contexts were averaged per position, weighted across the concurrencies where B occurs.
- **Decode, B64, B96, B128.** The same method on Kimi K3 runs at c72 to c96, which spend most of their decode time in those programs. B64 re-checks on the submission's c72 run. No stored run holds per-step batch contents, and the absolute total context is not validated.
- **B32 at 1M.** The B32 mix with its longest request at 1000K, to exercise 1M tables.
- **B24.** The B32 mix without every 4th request, which keeps its spread. No stored run holds per-step batch contents; the c48 runs' median count is 24.
- **B48.** The B64 mix without every 4th request, the same way.
- **B80.** The B96 mix without every 6th request, the same way.
- **Prefill.** New tokens on a cached prefix at the sizes K3 runs show, plus a cold window and a two-piece window.

Where each batch matters, from the K3 submission runs, as a share of busy decode time:

| Run | Decode max-num-seqs | Idle | 1 | 2 | 3-4 | 5-8 | 9-16 | 17-32 | 33-48 | 49-64 | 65-96 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c1, 7 drafts | 1 | 62% | 100% | | | | | | | | |
| c4 | 2 | 48% | 72% | 28% | | | | | | | |
| c8, 7 drafts at B1, 3 above | 8 | 22% | 41% | 30% | 26% | 3% | | | | | |
| c16, 7 drafts at B1, 3 above | 8 | 7% | 12% | 14% | 35% | 38% | | | | | |
| c32, 7 drafts at B1, 3 above | 16 | 0.3% | | | | 23%, with 1-4 | 77% | | | | |
| c48, DP2, 3 drafts | 32 | 0.2% | | | | | | 86% | | | |
| c72, DP2, plain | 128 | 0.4% | | | | | | | | 43% | 37% |

At c48 with a decode cap of 32 the real count is mostly 17-32, median 24, so B32 is padded. Kimi-K3.1 runs 17-24 requests with at most 12 in each DP group in the 24-request program. At c8 to c32 these runs serve 7 drafts only at B1, and a K3 c4 recipe also serves B2x8. No recipe serves B1x4, B4x8 or B8x8. A c48 DCP32 plain point at decode max-num-seqs 64 also exists; no row here covers it.

## Decode shapes

A shape is a batch of B requests at k drafts, so the verify step processes B x (k + 1) rows: B16x4 is 16 requests at 3 drafts, 64 rows. Each number below is one request's KV context in the batch. K is 1,024 tokens.

| Batch | KV context of each request |
|---|---|
| B1 | 340K at c1, 245K at c8 |
| B2 | 147K, 302K |
| B4 | 96K, 138K, 198K, 377K |
| B8 | 63K, 92K, 118K, 144K, 170K, 215K, 334K, 579K |
| B16 | 44K, 62K, 77K, 90K, 100K, 109K, 120K, 131K, 145K, 159K, 178K, 199K, 227K, 288K, 461K, 661K |
| B24 | 16K, 25K, 33K, 46K, 51K, 57K, 68K, 74K, 81K, 95K, 102K, 111K, 130K, 141K, 152K, 179K, 192K, 203K, 229K, 244K, 267K, 393K, 499K, 610K |
| B32 | 16K, 25K, 33K, 39K, 46K, 51K, 57K, 62K, 68K, 74K, 81K, 88K, 95K, 102K, 111K, 119K, 130K, 141K, 152K, 166K, 179K, 192K, 203K, 216K, 229K, 244K, 267K, 313K, 393K, 499K, 610K, 699K |
| B32 at 1M | as B32, with 699K replaced by 1000K |
| B48 | 5K, 6K, 9K, 16K, 19K, 24K, 33K, 37K, 39K, 44K, 47K, 50K, 56K, 59K, 62K, 70K, 73K, 77K, 85K, 88K, 91K, 97K, 99K, 102K, 107K, 110K, 113K, 120K, 124K, 128K, 137K, 142K, 148K, 160K, 166K, 173K, 187K, 194K, 204K, 222K, 234K, 248K, 284K, 314K, 357K, 472K, 546K, 610K |
| B64 | 5K, 6K, 9K, 12K, 16K, 19K, 24K, 29K, 33K, 37K, 39K, 42K, 44K, 47K, 50K, 53K, 56K, 59K, 62K, 66K, 70K, 73K, 77K, 81K, 85K, 88K, 91K, 94K, 97K, 99K, 102K, 104K, 107K, 110K, 113K, 116K, 120K, 124K, 128K, 132K, 137K, 142K, 148K, 155K, 160K, 166K, 173K, 180K, 187K, 194K, 204K, 213K, 222K, 234K, 248K, 263K, 284K, 314K, 357K, 405K, 472K, 546K, 610K, 690K |
| B80 | 3K, 3K, 4K, 4K, 4K, 6K, 7K, 9K, 11K, 13K, 18K, 22K, 24K, 27K, 29K, 33K, 35K, 36K, 38K, 40K, 44K, 46K, 48K, 51K, 53K, 57K, 59K, 61K, 64K, 66K, 71K, 73K, 75K, 78K, 80K, 85K, 87K, 90K, 92K, 94K, 98K, 100K, 103K, 105K, 107K, 111K, 114K, 116K, 118K, 120K, 125K, 128K, 130K, 133K, 136K, 143K, 148K, 153K, 159K, 165K, 176K, 182K, 187K, 192K, 197K, 209K, 216K, 222K, 230K, 238K, 261K, 277K, 296K, 320K, 350K, 438K, 485K, 538K, 591K, 654K |
| B96 | 3K, 3K, 4K, 4K, 4K, 5K, 6K, 7K, 9K, 11K, 13K, 15K, 18K, 22K, 24K, 27K, 29K, 31K, 33K, 35K, 36K, 38K, 40K, 42K, 44K, 46K, 48K, 51K, 53K, 55K, 57K, 59K, 61K, 64K, 66K, 68K, 71K, 73K, 75K, 78K, 80K, 82K, 85K, 87K, 90K, 92K, 94K, 96K, 98K, 100K, 103K, 105K, 107K, 109K, 111K, 114K, 116K, 118K, 120K, 123K, 125K, 128K, 130K, 133K, 136K, 139K, 143K, 148K, 153K, 159K, 165K, 171K, 176K, 182K, 187K, 192K, 197K, 203K, 209K, 216K, 222K, 230K, 238K, 247K, 261K, 277K, 296K, 320K, 350K, 394K, 438K, 485K, 538K, 591K, 654K, 709K |
| B128 | 2K, 3K, 3K, 3K, 3K, 3K, 3K, 4K, 4K, 4K, 4K, 4K, 5K, 5K, 6K, 8K, 9K, 10K, 11K, 13K, 15K, 16K, 18K, 19K, 20K, 21K, 22K, 23K, 24K, 26K, 27K, 28K, 30K, 31K, 32K, 34K, 35K, 36K, 38K, 39K, 40K, 42K, 43K, 45K, 46K, 47K, 48K, 50K, 51K, 53K, 55K, 56K, 58K, 60K, 63K, 64K, 66K, 68K, 70K, 72K, 73K, 75K, 76K, 78K, 79K, 81K, 83K, 84K, 86K, 87K, 89K, 90K, 92K, 94K, 96K, 98K, 100K, 102K, 104K, 106K, 108K, 109K, 111K, 113K, 115K, 117K, 119K, 122K, 123K, 126K, 128K, 131K, 134K, 137K, 140K, 143K, 147K, 151K, 155K, 158K, 162K, 165K, 169K, 173K, 176K, 180K, 184K, 189K, 195K, 205K, 215K, 225K, 234K, 242K, 249K, 256K, 264K, 272K, 286K, 317K, 362K, 415K, 459K, 494K, 530K, 583K, 657K, 720K |

Plain decode uses the same mixes with no drafts.

## Prefill shapes

`NxM@P` is M prompts of N new tokens per step, each on a cached prefix of P tokens. Prefixes are multiples of 512 in serving; these are too.

| Shape | `--prompts` case | What it represents |
|---|---|---|
| 640@68K | `640x1@69632` | Small append, about p25 of new tokens |
| 1856@114K | `1856x1@116736` | Median append |
| 3072@200K | `3072x1@204800` | Large append, about p75 |
| 2048@320K | `2048x1@327680` | Append at c1, where the cached p50 is about 300K |
| 2048@512K | `2048x1@524288` | Long history at c1 to c4, about p90 |
| 8192@56K | `8192x1@57344` | Full window, its median prefix |
| 8192@152K | `8192x1@155648` | Full window, its p90 prefix |
| 8192@0 | `8192x1` | Cold window: full misses carry 22-47% of computed tokens |
| 2x1536@80K | `1536x2@81920` | Two appends in one window, the typical multi-piece case |

Stress cases only, not seen in these runs at c32 and below: 8192@352K (`8192x1@360448`), and four appends in one window, 4x1856@114K (`1856x4@116736`), under 0.5% of windows everywhere.

New tokens per request in K3 runs: p10 0.5K, p25 0.8-1K, p50 1.7-2.4K, p75 3.6-4.1K, p90 8.6-10.9K, p99 72-137K. Input length: c1 p50 320K, p90 510K; c8 to c32 p50 105-113K, p90 266-356K.

## Before you run

- Run on compute nodes against a job holding one whole 2x2x4 slice. Each row group below runs in its own process.
- Set these once:

```zsh
export LIBTPU_INIT_ARGS="--xla_tpu_enable_diagnostic_coordinator=false --tpu_hbm_report_enable=false --enable_runtime_uptime_telemetry=false --xla_tpu_dvfs_p_state=7"
JOB=<job id>
VENV=$PWD/.venv
SNAPSHOT=<Kimi-K3.1-Pro snapshot>
PRESHARD=<K3.1 pre-shard directory, see tools/megakernel/preshard.py>
DRAFT=<Kimi-K3.1-Pro-DSpark snapshot>
```

- Build `--mix` values with this helper. It turns a list in K into `CxN` form:

```zsh
B1="340"
B1C8="245"
B2="147 302"
B4="96 138 198 377"
B8="63 92 118 144 170 215 334 579"
B16="44 62 77 90 100 109 120 131 145 159 178 199 227 288 461 661"
B24="16 25 33 46 51 57 68 74 81 95 102 111 130 141 152 179 192 203 229 244 267 393 499 610"
B32="16 25 33 39 46 51 57 62 68 74 81 88 95 102 111 119 130 141 152 166 179 192 203 216 229 244 267 313 393 499 610 699"
B32M1="16 25 33 39 46 51 57 62 68 74 81 88 95 102 111 119 130 141 152 166 179 192 203 216 229 244 267 313 393 499 610 1000"
B48="5 6 9 16 19 24 33 37 39 44 47 50 56 59 62 70 73 77 85 88 91 97 99 102 107 110 113 120 124 128 137 142 148 160 166 173 187 194 204 222 234 248 284 314 357 472 546 610"
B64="5 6 9 12 16 19 24 29 33 37 39 42 44 47 50 53 56 59 62 66 70 73 77 81 85 88 91 94 97 99 102 104 107 110 113 116 120 124 128 132 137 142 148 155 160 166 173 180 187 194 204 213 222 234 248 263 284 314 357 405 472 546 610 690"
B80="3 3 4 4 4 6 7 9 11 13 18 22 24 27 29 33 35 36 38 40 44 46 48 51 53 57 59 61 64 66 71 73 75 78 80 85 87 90 92 94 98 100 103 105 107 111 114 116 118 120 125 128 130 133 136 143 148 153 159 165 176 182 187 192 197 209 216 222 230 238 261 277 296 320 350 438 485 538 591 654"
B96="3 3 4 4 4 5 6 7 9 11 13 15 18 22 24 27 29 31 33 35 36 38 40 42 44 46 48 51 53 55 57 59 61 64 66 68 71 73 75 78 80 82 85 87 90 92 94 96 98 100 103 105 107 109 111 114 116 118 120 123 125 128 130 133 136 139 143 148 153 159 165 171 176 182 187 192 197 203 209 216 222 230 238 247 261 277 296 320 350 394 438 485 538 591 654 709"
B128="2 3 3 3 3 3 3 4 4 4 4 4 5 5 6 8 9 10 11 13 15 16 18 19 20 21 22 23 24 26 27 28 30 31 32 34 35 36 38 39 40 42 43 45 46 47 48 50 51 53 55 56 58 60 63 64 66 68 70 72 73 75 76 78 79 81 83 84 86 87 89 90 92 94 96 98 100 102 104 106 108 109 111 113 115 117 119 122 123 126 128 131 134 137 140 143 147 151 155 158 162 165 169 173 176 180 184 189 195 205 215 225 234 242 249 256 264 272 286 317 362 415 459 494 530 583 657 720"
mix() { local out=() b c; for b in "$@"; do local row=""; for c in ${=${(P)b}}; do row+="$((c*1024))x1,"; done; out+=("${row%,}"); done; echo "${(j:/:)out}"; }
```

Set `LAYOUT`, `BATCHES`, `CONTEXTS`, `COMPILED`, `EXTRA` and `DRAFTS` from the tables below for each row group. For example, for B16x4 and B8x4: `LAYOUT="--set attention_dp=2 --set dcp_group=16" BATCHES="B16 B8" CONTEXTS=1152 COMPILED=8,16 EXTRA="--table-pages 128" DRAFTS="--dspark $DRAFT --spec-drafts 3 --acceptance 1,1,0.08,0,0,0,0"`.

`--mix` takes one list per batch, separated by `/`. All batches in one `--mix` run in one process against one pool.

## Decode commands

Decode adds one flag, as the decode role serves: `export LIBTPU_INIT_ARGS="$LIBTPU_INIT_ARGS --xla_tpu_sink_dma_done=true"`. Prefill does not use it.

```zsh
.venv/bin/python -u -m tools.megakernel --jobid "$JOB" --venv "$VENV" \
  --presharded "$PRESHARD" --kv-cache-dtype fp8 --dsa-config "$SNAPSHOT" --json results.jsonl $=LAYOUT \
  bench decode --batches "" --contexts "$CONTEXTS" --mix "$(mix $=BATCHES)" --compiled "$COMPILED" \
  --steps 48 --repeats 9 --reset-repeats $=EXTRA $=DRAFTS
```

| Setting | Value |
|---|---|
| `$DRAFTS`, 3 drafts | `--dspark $DRAFT --spec-drafts 3 --acceptance 1,1,0.08,0,0,0,0` |
| `$DRAFTS`, 7 drafts | `--dspark $DRAFT --spec-drafts 7 --acceptance 1,1,1,0.16,0,0,0` |
| `$DRAFTS`, plain | empty |
| `$LAYOUT`, DP2 x DCP16 | `--set attention_dp=2 --set dcp_group=16` |
| `$LAYOUT`, DCP32 | empty |

The `--acceptance` rates are the recipes' synthetic acceptance lengths (3.08 with 3 drafts, 4.16 with 7), spread over the drafts as serving spreads them: whole drafts accepted first, then the fraction.

| Rows | Layout | Drafts | `$BATCHES` | `$COMPILED` | `$CONTEXTS` | `$EXTRA` | Pool blocks |
|---|---|---|---|---|---|---|---|
| B2x4, B4x4 | DP2 x DCP16 | 3 | `B2 B4 B8 B16` | 2,4,8,16 | 1152 | `--table-pages 128` | 1025 |
| B8x4, B16x4 | DP2 x DCP16 | 3 | `B16 B8` | 8,16 | 1152 | `--table-pages 128` | 1025 |
| B24x4, Kimi-K3.1 | DP2 x DCP16 | 3 | `B24` | 24 | 1152 | `--table-pages 128` | 1537 |
| B32x4 | DP2 x DCP16 | 3 | `B32` | 32 | 1152 | `--table-pages 128` | 2049 |
| B32x4 at 1M | DP2 x DCP16 | 3 | `B32M1` | 32 | 1036864 | | 2049 |
| B48x4, Kimi-K3.1 | DP2 x DCP16 | 3 | `B48` | 48 | 1152 | `--table-pages 128 --compact-tables` | 495 |
| B16x4 | DCP32 | 3 | `B16` | 2,4,8,16 | 1028672 | | 1025 |
| B1x4 | DCP32 | 3 | `B1` | 1,16 | 1028672 | `--pool-blocks 1025` | 1025 |
| B2x4, B4x4, B8x4 | DCP32 | 3 | `B2 B4 B8` | 2,4,8 | 1028672 | | 513 |
| B1x8 | DCP32 | 7 | `B1 B1C8` | 1 | 1028672 | `--pool-blocks 513` | 513 |
| B2x8 | DCP32 | 7 | `B2` | 1,2 | 1028672 | `--pool-blocks 513` | 513 |
| B4x8, B8x8 | DCP32 | 7 | `B4 B8` | 2,4,8 | 1028672 | | 513 |
| Plain B8, B16, B32 | DP2 x DCP16 | 0 | `B8 B16 B32` | 8,16,32 | 1036864 | | 2049 |
| Plain B64, B96, B128 | DP2 x DCP16 | 0 | `B64 B96 B128` | 64,96,128 | 1152 | `--table-pages 128 --compact-tables` | 1067 |
| Plain B48, Kimi-K3.1 | DP2 x DCP16 | 0 | `B48` | 48 | 1152 | `--table-pages 128 --compact-tables` | 495 |
| Plain B80, Kimi-K3.1 | DP2 x DCP16 | 0 | `B80` | 80 | 1152 | `--table-pages 128 --compact-tables` | 743 |

Without `--pool-blocks` the pool follows the rows in the mix. DP2 x DCP16 3-draft verifies score whole pages, as serving's 128-page tables give them: at `--contexts 1152` without `--table-pages 128` the decoder refuses them at export. These compile lists follow the K3 recipes, and the bench runs one draft width per process, so B1x8 and the 3-draft rows do not share a process as they do in serving.

`--contexts 1028672` gives 64-page tables at DCP32 and `--contexts 1036864` gives 128-page tables at DP2, serving's widths at `--max-model-len 1048576`. Check the pool on the decode log line "K3 decode: ... (N blocks)".

For Kimi-K3, use its own `--presharded` and `--dspark`, and drop `--dsa-config`.

## Prefill command

```zsh
.venv/bin/python -u -m tools.megakernel --jobid "$JOB" --venv "$VENV" \
  --presharded "$PRESHARD" --kv-cache-dtype fp8 --dsa-config "$SNAPSHOT" --json results.jsonl \
  bench prefill --prompts 640x1@69632,1856x1@116736,3072x1@204800,2048x1@327680,2048x1@524288,8192x1@57344,8192x1@155648,8192x1,1536x2@81920 \
  --repeats 5 --token-file "$REAL_TEXT_IDS_NPY"
```

`--token-file` is a `.npy` of int32 token ids from real text. Use real text: synthetic prefixes misstate selection cost, and K3 and K3.1 must both use the same kind. For 1M capacity, the bench needs a `--max-model-len 1048576` flag that is not on this branch. Without it the bench sizes capacity from the longest context, so step times can differ.

## Comparing results

- Compare only runs with the same batch list, pool, table width, flags and repeat method. Batch list and pool move timing, and block layout changes synthetic keys and tokens: differences under about 0.4 ms at B16x4 are not resolved between runs that differ in pool or width unless tokens match.
- `--reset-repeats` runs the same tokens every repeat, so repeats are comparable. Runs without it read differently. Do not mix the two.
- Use `--save-tokens tokens.npz` and compare tokens for any change meant to be exact.
- The decode mixes fill the caches with synthetic index keys, which misstate the cost of work that depends on the keys, such as the DSA top-k select. Also time such a change on real text: `--batches "" --mix <context>x<rows> --token-file "$REAL_TEXT_IDS_NPY"` with the row group's other flags, without `--reset-repeats`, comparing arms repeat by repeat. When the two disagree, the real-text rows decide.
- `--fragment-pages` puts each row's pages in serving's free-list order. Check it for changes that may depend on page order.
- Phase scopes move time between regions, so compare totals only between runs without scopes.
- Step time alone does not settle a change. Its compile list and instruction layout can move other shapes, so re-time every shape the change touches.
