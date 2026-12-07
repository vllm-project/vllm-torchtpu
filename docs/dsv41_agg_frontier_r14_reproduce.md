# Reproducing the DSv4.1-Flash TPU v7x Agg Frontier (r14, official cap=300 harness)

How to reproduce every green-star point on `r14_cap300_measured.png`: DeepSeek-V4.1-Flash, aggregated serving, 4-chip TPU v7x (DP8/EP8), on the official AgentX harness (Dec 3 bench image, `IDLE_GAP_CAP=300`).

> [!IMPORTANT]
> All 11 points use **one code version with no custom patches**: Vitalii Dziuba's Forge **r14 merge** tree, overlaid on one pinned server image. Points differ only in serving settings (concurrency, chunk size, KV size, Engram placement).


## 1. Code and images

| Item | Value |
|---|---|
| vllm-torchtpu source (Forge r14 merge) | `gs://cloud-devkit/users/vdziuba/vllm-torchtpu-src/cmp-224b9482/r14-merge/src-2eec3ff9b26a.tar.gz` (md5 `GCq8Su6v7EELu7ANu81vJw==`, 2,044,530 bytes; last written 2026-12-03 09:09 UTC) |
| Forge commit | `2eec3ff9b26aab18f4d3e80b05c008da1d82be83` (parent of the Forge r15 merge bundle) |
| Forge branch (confirmed from the r14 merge bundle) | `forge/project_deepseek_v4.1_flash/campaign_dsv41_agentx_e2e_vdziuba.work/r14/merge` → `2eec3ff9b26a…` (163 commits on `epic/dsv41` base `11edf50e2`; `src/` byte-identical to the tarball) |
| **GitHub branch** | [`vllm-project/vllm-torchtpu` @ `yangjieyj/dsv41-agg-frontier-r14`](https://github.com/vllm-project/vllm-torchtpu/tree/yangjieyj/dsv41-agg-frontier-r14): full Forge history up to `2eec3ff9b26a`, plus one docs-only commit `85bf3667bebf` (this guide) |
| Server image | `us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu-ci/vllm-torchtpu@sha256:70abf13c08685c39daba66995abcdb7d6417f1b719d7e96d9eeeee435013408a` |
| Bench image (official, Dec 3 `:latest`) | `us-central1-docker.pkg.dev/cloud-tpu-inference-test/inferencex/inferencex-agentx@sha256:fa6013c4f69212f2109824e5f871932df0fefc68d61d55b97b81e559c6d8f70d` |
| Harness setting | `IDLE_GAP_CAP=300` (sets `AIPERF_TRACE_IDLE_GAP_CAP_SECONDS=300`) |
| CDK recipe | `dsv41-agg-forge-chunk`: `recipes/experimental/yangjieyj/dsv41-agg-forge-chunk.yml` in `cloud-devkit-recipes` (branch `yangjieyj/dsv41-agg-forge-chunk`) |

At startup the recipe overlays the tarball's `src/vllm_torchtpu` onto the server image (`VLLM_TORCHTPU_SRC`). vLLM core, torch-tpu and libtpu come from the image. You need both pieces, and both are pinned.

> [!NOTE]
> The recipe has additional optional variables (`SRPT_MAX_HOLDS`, `SHM_DP_ALLREDUCE`, `PACKED_PROMPT_IDS`, `ENGRAM_ROUND_TRIP_TRIM`, `FAST_CALL_PLAN`, `PROFILE*`). All are **off by default** and none is used by the frontier points. I re-rendered the c16 and c256 commands with the current recipe and got byte-identical JobSets.

## 2. Frontier points

All runs: 3600 s, 0 errors, GSC cluster (`cloud-tpu-shared-capacity-gsc`), `cdk-p0`. Mtok/$ = total tok/s ÷ 4 chips × 3600 ÷ 1.21 $/chip-hr ÷ 1e6.

| Conc | Chunk (`MAX_NUM_BATCHED_TOKENS`) | `KV_BYTES` | `ENGRAM_HBM` | Mtok/$ | p90 intvty | p50 | TTFT p50/p90 (s) | vs GB200 at same p90 | Job |
|---|---|---|---|---|---|---|---|---|---|
| 256 | 384 | 30064771072 (28 GiB) | first | **1,059.4** | 110.2 | 122.7 | 1.01 / 4.43 | ~144% of GB200 peak | `j-1585f194-d6ae-4696-96bd` |
| 256 | 256 | 30064771072 | first | **1,009.3** | 139.0 | — | 2.44 / 12.77 | ~147% | `j-2adede49-915d-4375-b290` |
| 192 | 256 | 30064771072 | first | **839.9** | 150.9 | — | 0.75 / 5.57 | ~129% | `j-8f1e6aa3-5375-4a9e-b0ac` |
| 128 | 128 | 27917287424 (26 GiB) | first | **564.3** | 207.0 | 228.5 | 0.80 / 6.63 | ~125% | `j-1751c69d-60a9-4d63-af83` |
| 96 | 128 | 27917287424 | first | **478.8** | 222.6 | 249.2 | 0.54 / 3.36 | ~131% | `j-3037bf2d-0ce1-4eca-ae20` |
| 64 | 128 | 27917287424 | first | **366.1** | 246.9 | 280.5 | 0.42 / 1.77 | ~127% | `j-51252421-3726-4055-9861` |
| 56 | 128 | 27917287424 | first | **323.8** | 257.9 | 305.5 | 0.37 / 1.42 | ~123% | `j-d48e8838-3843-4c50-8680` |
| 48 | 128 | 27917287424 | first | **270.1** | 273.4 | 341.9 | 0.36 / 1.27 | ~116% | `j-f90cf91a-f50a-4c47-84cc` |
| 40 | 128 | 27917287424 | first | **226.5** | 282.9 | 378.0 | 0.34 / 1.12 | ~102% | `j-7196ea43-9960-4239-aac1` |
| 32 | 1024 | 12884901888 (12 GiB) | **all** | **193.4** | 301.2 | 495.9 | 0.17 / 0.38 | ~95% | `j-159614bc-d935-45fc-8140` |
| 16 | 1024 | 12884901888 | **all** | **87.8** | 427.5 | 571.9 | 0.14 / 0.34 | ~118% | `j-348bae76-17c8-43af-b85e` |

GB200 reference: vLLM FP4 agg on the official cap=300 harness, points (p90, Mtok/$) = (121.8, 733.9), (196.9, 520.1), (214.1, 403.7), (232.0, 323.8), (268.8, 236.8), (444.4, 57.0), (543.5, 37.7), (613.5, 18.5). "vs GB200" is linear interpolation between neighbouring GB200 points.

Settings common to every point:

```
VLLM_TORCHTPU_SRC=gs://cloud-devkit/users/vdziuba/vllm-torchtpu-src/cmp-224b9482/r14-merge/src-2eec3ff9b26a.tar.gz
BENCH_IMAGE=us-central1-docker.pkg.dev/cloud-tpu-inference-test/inferencex/inferencex-agentx@sha256:fa6013c4f69212f2109824e5f871932df0fefc68d61d55b97b81e559c6d8f70d
IDLE_GAP_CAP=300  DURATION=3600  MAX_NUM_SEQS=64
DP_PREFIX_AFFINITY_LOAD_MARGIN=1000000   # sticky prefix affinity
QB_CHIP_SPLIT=1  SHARED_CHIP_SPLIT=1  MODULE_DIRECT_CALL=1
GSC=1
```

## 3. How to run a point

From a cloud-devkit checkout with the recipe:

```bash
cd ~/cloud-devkit
cdk job create dsv41-agg-forge-chunk \
  --cluster cloud-tpu-shared-capacity-gsc \
  --tags dsv41-agg-r14-repro,c16 \
  CONC=16 DURATION=3600 \
  VLLM_TORCHTPU_SRC=gs://cloud-devkit/users/vdziuba/vllm-torchtpu-src/cmp-224b9482/r14-merge/src-2eec3ff9b26a.tar.gz \
  BENCH_IMAGE=us-central1-docker.pkg.dev/cloud-tpu-inference-test/inferencex/inferencex-agentx@sha256:fa6013c4f69212f2109824e5f871932df0fefc68d61d55b97b81e559c6d8f70d \
  IDLE_GAP_CAP=300 MAX_NUM_BATCHED_TOKENS=1024 MAX_NUM_SEQS=64 \
  KV_BYTES=12884901888 ENGRAM_HBM=all \
  DP_PREFIX_AFFINITY_LOAD_MARGIN=1000000 \
  QB_CHIP_SPLIT=1 SHARED_CHIP_SPLIT=1 MODULE_DIRECT_CALL=1 GSC=1
```

For other points, change `CONC`, `MAX_NUM_BATCHED_TOKENS`, `KV_BYTES` and `ENGRAM_HBM` per the table. The exact original command and rendered JobSet for every point are in the freeze directory (§5).

Notes:
- `cdk job create` takes `KEY=VALUE` positionally. Run it from the cloud-devkit dir and pass the recipe name, not a path.
- One 4-chip job uses one v7x 2x2x1 slice. On a **cold** compile cache, expect about 1.5–2 h of startup before the 1 h benchmark (the GSC compile cache is per pod). Node preemption restarts the job from scratch.
- `cdk-p0` allows ≤16 chips per user per cluster. After submitting, confirm `priority_class: cdk-p0` with `cdk job desc`.

## 4. Reading results

```
gs://cloud-devkit/jobs/<job-id>/outputs/**/deepseek_v41_flash_fp8_tpu_v7x_ix_conc_<C>.json   # aggregate
gs://cloud-devkit/jobs/<job-id>/outputs/**/conc_<C>/agentx_metrics.json                       # detailed
gs://cloud-devkit/jobs/<job-id>/outputs/**/conc_<C>/aiperf_artifacts/profile_export.jsonl     # per request
```

Key fields in `agentx_metrics.json`: `total_token_throughput` (→ Mtok/$ formula above), `p90_interactivity_tok_s`, `median_interactivity_tok_s`, `median_ttft_ms`, `p90_ttft_ms`, `kv_cache_hit_rate`, `records_error_dropped` (must be 0). Interactivity = 1000 / TPOT, with TPOT = (latency − TTFT)/(OSL − 1), so TTFT is not part of it.

Expected run-to-run noise: about ±1.5% p90 and ±0.2% Mtok/$. Four repeat runs of the earlier c16 config gave 87.6–87.7M @ p90 403–414. Expected prefix-cache hit is about 96% at c16–c64 and about 91–94% at c192–c256.

## 5. Frozen artifacts

`gs://cloud-devkit/users/yangjieyj/frontier-freeze/frontier-freeze-r14-cap300/`:
- `src-2eec3ff9b26a.tar.gz` plus `SHA256SUMS`: a byte-identical copy of the r14 tarball (same md5 as the original)
- `dsv41-agg-forge-chunk.yml.current`: recipe snapshot
- `README.md`
- `jobs/<job-id>.{recipe.yaml,recipe.raw.yaml,cmd.txt}`: the rendered JobSet and the exact `cdk job create` command for every star (plus earlier c16/c32 references)

## 6. Why the settings differ by concurrency (short version)

- **c40–c256: small chunks (128–384) with large KV (26–28 GiB).** At these concurrencies, small prefill chunks give the best p90 interactivity. 28 GiB KV keeps the prefix hit high at c192–c256.
- **c16/c32: chunk 1024 with `ENGRAM_HBM=all` and 12 GiB KV.** Here the decode step is bound by host-side Python work: the busy rank's host loop is about 7.3 ms vs about 5.2 ms of device work (XProf, job `j-fccf4a5d-fe2a-4859-a340`). Moving all Engram tables to HBM removes the host Engram path and gives +3–5% p90/p50. 12 GiB KV is needed because 14 GiB runs out of HBM at chunk 1024.
- Over a dozen settings-only A/Bs at c16/c32 (chunk 128–2048, prefill-schedule interval, affinity, SRPT holds) and two host-overhead code A/Bs (James's host patches, `FAST_CALL_PLAN`) were flat or worse. Details are in `wideep_optimization_log.md`.

## 7. Known caveats (not yet submission-ready)

- The runtime source overlay on a private CI image breaks the "pinned image runs as shipped" rule. Fix: bake r14 plus the PR #3397 padding fix into one pinned image and re-run.
- The client `agentx_client.sh` carries a coverage `sed` patch (0.95→0.80). Remove it and re-run.
- Check our acceptance length (3.51) against the new upstream golden file `golden_al_distribution/deepseek-v4.1-flash__dspark__native__probabilistic-block.yaml` (InferenceX main, Dec 5).
- The full eval suite and the aggregate-JSON metadata (hardware, image, model and spec-decoding fields) are still open.
- **What is measured vs derived.** Every TPU number in §2 (Mtok/$, p90, p50, TTFT) comes from a real 3600 s run, and the job ID is listed. GB200 numbers are the published official measurements. The only derived column is "vs GB200", a linear interpolation between GB200's two measured points that bracket our p90.
- **Every TPU point is a single run (n=1).** Expected noise is about ±1.5% p90 (from 4 repeats of the earlier c16 config). Two configs have near-replicates: c16 Engram-all plus `FAST_CALL_PLAN` gave 87.8M @ 431.0 (j-2b243530), and c32 gave 193.4M @ 294.4 (j-93ea19b5). Re-run key points before relying on them.
- c16's "~118%" sits on a steep part of GB200's curve (between its points at p90 268.8 and 444.4), so the percentage is sensitive to small p90 changes. Against GB200's measured point at p90 444.4 (57.0M), we're higher on throughput (87.8M) but a bit lower on p90 (427.5).
