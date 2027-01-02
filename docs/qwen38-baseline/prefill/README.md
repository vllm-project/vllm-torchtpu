# Qwen3.8-2.4T prefill baseline harness

Scripts and cdk recipes that measure Qwen3.8-2.4T prefill on TPU v7 (Exos tpu7x
slices) with `vllm serve`, and the numbers behind the prefill dashboard (cdk
dash `d-77faa749-677b-4028-ae3a`). The preset recipes `q38-prefill-nvfp4` and
`q38-prefill-fp8` rerun the dashboard's points; the base recipe `q38pb-prefill`
runs any other configuration.

## Numbers

| Checkpoint | Chips, layout | Workload | tok/s/chip @ mean TTFT, frontier | cdk job |
| --- | --- | --- | --- | --- |
| NVFP4 | 16, PP4 x PCP8 | W1 | 6,876 @ 0.90 s to 7,342 @ 2.24 s | `j-32dc54e8-c071-4aff-9548` |
| NVFP4 | 16, PP4 x PCP8 | W2 | 3,197 @ 0.80 s to 3,504 @ 2.94 s | `j-32dc54e8-c071-4aff-9548` |
| FP8 | 32, PP8 x PCP8 | W1 | 6,675 @ 0.77 s to 7,070 @ 1.75 s | `j-7b8dcfb8-2865-43bf-863e` |
| FP8 | 32, PP8 x PCP8 | W2 | 3,166 @ 0.81 s to 3,455 @ 3.57 s | `j-7b8dcfb8-2865-43bf-863e` |

- Qwen3.8-2.4T-A95B, all 92 layers, dummy weights (`--load-format dummy`).
  NVFP4 routed experts run W4A8 in fused EP MoE v2; FP8 routed experts are
  per channel. Attention, GDN and shared-expert projections run online FP8
  (per channel).
- Prefill only: one output token, prefix caching on, a client that sends token
  ids, closed loop at concurrency c. W1: unique 8,192-token prompts. W2: a
  cached 122,880-token prefix plus 8,192 new tokens.
- tok/s/chip: new (uncached) prompt tokens per second per chip over the steady
  window (completions K+1 to N-K of N = max(64, 16 c), K = max(10, c)); TTFT:
  the mean over the same window. A row runs from its best point under 1 s of
  TTFT to its last point that adds more than 1% throughput; the cells are
  under "Expected numbers".
- One engine per slice: pipeline x prefill context parallel, expert parallel
  inside each stage.
- Software: `src/` of this branch at 430ba8770 (the later commits change
  tests and documentation only) as an overlay on the CI image of main
  33c2fc151 (vLLM 0.34.0, jax 0.12.0, torch 2.13.0), with torch_tpu
  0.3.0.dev20261231200816 and libtpu 0.0.56.dev20261231 installed over the
  image.
- Every point runs `TPU_PP_STEP_FLOOR=1`, `TPU_PP_LAST_STAGE_ASYNC_OUTPUT=1`,
  `TPU_GDN_VECTOR_METADATA=1`, `TPU_GDN_NORM_QUANT_FUSED=kernel`,
  `TPU_GDN_PCP_PROJECTION_TOKENS=256`, `TPU_PCP_ATTN_CAUSAL_FAST_BLOCKS=1`,
  `TPU_PCP_ATTN_CAUSAL_KV_GROUPS=2`, `TPU_PCP_ATTN_DENSE_STATE=1` and
  `TPU_GDN_PCP_PROJECTION_WEIGHT_SLOTS=3`, with the `--additional-config` key
  `tpu_pcp_attn_kv_pages: 4` (4-page attention history blocks). FP8 points add
  `MOE_FUSED_EP_V2_FP8_STREAM=4` and
  `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random` (dummy FP8 weights
  route unevenly otherwise).
- The GDN weight ring (`TPU_GDN_PCP_PROJECTION_WEIGHT_SLOTS=3`) is bit-exact
  with the per-channel FP8 GDN weights these points run; with BF16 weights in
  small pieces, a few values can differ in the last bit.

## Reproduce

Needs cdk with access to the Exos tpu7x pool (a 4x4 slice for NVFP4, a 2x4x4
slice for FP8), a cloud-devkit-recipes checkout from 2026-12-17 or later, and a
clone of vllm-torchtpu at this branch. `make_mapdir.sh` needs git, curl,
python3, tar, gzip and sha256sum, access to huggingface.co (a public tokenizer)
and the public libtpu nightly bucket, and a Google login (`gcloud auth
print-access-token`) for the torch_tpu nightly.

```bash
# 0. A clone at this branch; run everything from its root.
git clone https://github.com/vllm-project/vllm-torchtpu.git && cd vllm-torchtpu
git checkout yinlin/q38-max-baseline

# 1. The map-dir (about 285 MB): overlay, gate list, tools, models, wheels.
docs/qwen38-baseline/prefill/make_mapdir.sh ~/q38pb-map

# 2. The recipes, into your cdk-recipes checkout (once), then a render to check it.
R=~/cloud-devkit-recipes
mkdir -p "$R/recipes/experimental/torchtpu-vllm"
cp -r docs/qwen38-baseline/prefill/cdk-recipes/recipes/experimental/torchtpu-vllm/q38pb \
  "$R/recipes/experimental/torchtpu-vllm/"
sed -e '/^#/d' -e '/^$/d' -e "s/your-cdk-user/$USER/" \
  docs/qwen38-baseline/prefill/cdk-recipes/recipes-entries.yml >> "$R/recipes.yml"
CDK_ROOT_DIR=$R cdk recipe render --cluster cdk-tpu-exos q38-prefill-fp8 > /dev/null && echo "recipes ok"

# 3. One job per format, after launch.sh's local checks.
export Q38PB_MAPDIR=~/q38pb-map Q38PB_RECIPES=$R
docs/qwen38-baseline/prefill/launch.sh q38-prefill-nvfp4
docs/qwen38-baseline/prefill/launch.sh q38-prefill-fp8
```

- `launch.sh PRESET` renders the preset, checks that the map-dir holds every
  file the job names, runs the overlay gate locally, refuses while a q38pb job
  is active on that slice size, then runs `cdk job create --cluster
  cdk-tpu-exos --pending-timeout-seconds 21600 --map-dir
  ~/q38pb-map:server:/root/inputs PRESET` from `$R` and appends the job id to
  `./q38pb-jobs.txt`. That command, run by hand from `$R` with
  `CDK_ROOT_DIR=$R`, creates the same job without the local checks. The
  account, cdk flags and tags are variables at the top of `launch.sh`.
- Each preset fixes every value that shapes the numbers (slice, image,
  overlay, wheels, models, arms, request counts, seed, client, libtpu flags);
  a job may repeat a fixed value but not change it.
  - `q38-prefill-nvfp4`: PP4 x PCP8 with the switches above (arm
    `pp4pcp8-best`) at c 5, 10, 12, 14, 16, 20, 32, and with the switches
    off (`pp4pcp8-default`) at c 5, 12, 16, 32.
  - `q38-prefill-fp8`: PP8 x PCP8 (`pp8pcp8-fubest`) at c 10, 20, 32, 40, 48,
    then PP4 x PCP16 on four 2x2x2 cube stages (`pp4pcp16-fucubebest`, its
    node order taken from the first arm's chip placement) at c 12, 16, 24.
    When the placement does not decode into one 2x2x1 box per host, the cube
    arm is skipped (`ARM_SKIPPED` in host 0's log); create the job again.
  - Both workloads run every c of an arm.
- Time: queue wait plus about 35 min (NVFP4) or 25 min (FP8) after the job's
  `BOOT` line.
- To rerun a dashboard job exactly as it ran, with its stored map-dir:
  `cdk job retry j-32dc54e8-c071-4aff-9548` or
  `cdk job retry j-7b8dcfb8-2865-43bf-863e`.
- `make_mapdir.sh` archives `src/` of 430ba8770 for any later commit of this
  branch, so the overlay is always the same: sha256
  `2445fd26b53e0eb11dd84763e156098c0129f46959bf2bead64b686626ed822f`, 74
  files in the gate list. Its two warnings are expected: the branch sits on a
  newer main (614d83c51) than the image (33c2fc151), and `pyproject.toml` pins
  another libtpu. The dashboard jobs ran that way, with the wheels the map-dir
  carries.
- The torch_tpu registry keeps nightlies only for a while. Without it, take
  both wheels from a dashboard job's stored map-dir (a cdk login can read
  it):

  ```bash
  mkdir -p ~/q38pb-wheels
  gcloud storage cat gs://cloud-devkit/jobs/j-32dc54e8-c071-4aff-9548/mapped-dirs/00-q38pb-map-r4g.tar.gz \
    | tar -xzf - -C ~/q38pb-wheels wheel
  docs/qwen38-baseline/prefill/make_mapdir.sh --wheel-dir ~/q38pb-wheels/wheel ~/q38pb-map
  ```

  `--hf-dir` likewise takes local tokenizer files, and `--repo CLONE` runs a
  copy of the script outside a clone.

## Dry run without a TPU

`test/mockrun.sh` runs host 0 of a rendered recipe locally against a mock
`vllm serve`, with the map-dir's tools, models and overlay. It needs cdk, the
cdk-recipes checkout, gcc, curl, and python3 with numpy, transformers and
PyYAML:

```bash
export Q38PB_MAPDIR=~/q38pb-map Q38PB_RECIPES=~/cloud-devkit-recipes
MOCK_RECIPE=q38-prefill-nvfp4 docs/qwen38-baseline/prefill/test/mockrun.sh nv
MOCK_RECIPE=q38-prefill-fp8 docs/qwen38-baseline/prefill/test/mockrun.sh fp8
```

Each takes about 20 min and ends with `cells=22 gate_ok=22 all_arms_done=1`
(NVFP4) or `cells=16 gate_ok=16 all_arms_done=1` (FP8) and `rc=0`; the
numbers are the mock's. The exit status is 3 when a cell or an arm did not run
as planned. The other variables are described at the top of `test/mockrun.sh`.

## Expected numbers

The dashboard jobs' cells at the presets' concurrencies: mean TTFT and new
prompt tokens/s per chip over the steady window. "Chart" marks the dashboard's
points. Every `pp4pcp8-best` and `pp8pcp8-fubest` cell also ran in another job
of the same configuration and landed within 0.8% of it, except NVFP4 W1 c 10
(3.0% less throughput here) and FP8 W1 c 20 (2.0% more).

NVFP4, 16 chips (`j-32dc54e8-c071-4aff-9548`):

| Arm | W | c | Mean TTFT (s) | tok/s/chip | Chart |
| --- | --- | ---: | ---: | ---: | --- |
| `pp4pcp8-best` | W1 | 5 | 0.42 | 6,090 | |
| `pp4pcp8-best` | W1 | 10 | 0.78 | 6,636 | |
| `pp4pcp8-best` | W1 | 12 | 0.90 | 6,876 | yes |
| `pp4pcp8-best` | W1 | 14 | 1.04 | 6,925 | |
| `pp4pcp8-best` | W1 | 16 | 1.16 | 7,124 | yes |
| `pp4pcp8-best` | W1 | 20 | 1.43 | 7,245 | yes |
| `pp4pcp8-best` | W1 | 32 | 2.24 | 7,342 | yes |
| `pp4pcp8-best` | W2 | 5 | 0.80 | 3,197 | yes |
| `pp4pcp8-best` | W2 | 10 | 1.54 | 3,344 | yes |
| `pp4pcp8-best` | W2 | 12 | 1.82 | 3,402 | yes |
| `pp4pcp8-best` | W2 | 14 | 2.11 | 3,420 | |
| `pp4pcp8-best` | W2 | 16 | 2.38 | 3,462 | yes |
| `pp4pcp8-best` | W2 | 20 | 2.94 | 3,504 | yes |
| `pp4pcp8-best` | W2 | 32 | 4.67 | 3,498 | |
| `pp4pcp8-default` | W1 | 5 | 0.53 | 4,869 | |
| `pp4pcp8-default` | W1 | 12 | 1.20 | 5,120 | |
| `pp4pcp8-default` | W1 | 16 | 1.49 | 5,522 | |
| `pp4pcp8-default` | W1 | 32 | 2.80 | 5,889 | |
| `pp4pcp8-default` | W2 | 5 | 0.92 | 2,778 | |
| `pp4pcp8-default` | W2 | 12 | 2.21 | 2,784 | |
| `pp4pcp8-default` | W2 | 16 | 2.75 | 2,984 | |
| `pp4pcp8-default` | W2 | 32 | 5.31 | 3,077 | |

FP8, 32 chips (`j-7b8dcfb8-2865-43bf-863e`):

| Arm | W | c | Mean TTFT (s) | tok/s/chip | Chart |
| --- | --- | ---: | ---: | ---: | --- |
| `pp8pcp8-fubest` | W1 | 10 | 0.43 | 5,947 | |
| `pp8pcp8-fubest` | W1 | 20 | 0.77 | 6,675 | yes |
| `pp8pcp8-fubest` | W1 | 32 | 1.19 | 6,930 | yes |
| `pp8pcp8-fubest` | W1 | 40 | 1.48 | 6,968 | |
| `pp8pcp8-fubest` | W1 | 48 | 1.75 | 7,070 | yes |
| `pp8pcp8-fubest` | W2 | 10 | 0.81 | 3,166 | yes |
| `pp8pcp8-fubest` | W2 | 20 | 1.54 | 3,348 | yes |
| `pp8pcp8-fubest` | W2 | 32 | 2.41 | 3,420 | yes |
| `pp8pcp8-fubest` | W2 | 40 | 2.98 | 3,448 | |
| `pp8pcp8-fubest` | W2 | 48 | 3.57 | 3,455 | yes |
| `pp4pcp16-fucubebest` | W1 | 12 | 0.58 | 5,270 | |
| `pp4pcp16-fucubebest` | W1 | 16 | 0.79 | 5,268 | |
| `pp4pcp16-fucubebest` | W1 | 24 | 1.12 | 5,548 | |
| `pp4pcp16-fucubebest` | W2 | 12 | 1.04 | 2,986 | |
| `pp4pcp16-fucubebest` | W2 | 16 | 1.37 | 3,042 | |
| `pp4pcp16-fucubebest` | W2 | 24 | 2.04 | 3,057 | |

## Comparing a run

Host 0's server log holds one `RESULT` line per cell (`steady_new_tok_s` is
the whole slice's; `gate=ok` means every request succeeded, with a steady
window and the workload's prefix-hit share). From
`docs/qwen38-baseline/prefill`, for a job of yours (`JOB`):

```bash
mkdir -p logs && ./getlog.sh JOB 0 logs/nv-h0.log
grep ' RESULT ' logs/nv-h0.log > logs/nv-results.txt
python3 -I -B model/compare.py logs/nv-results.txt --pp4pcp16 cube --pred pred_frontier.csv \
  --csv logs/nv_cmp.csv > logs/nv_cmp.txt
python3 -I analysis/frontier.py --log "logs/nv-h0.log:pp4pcp8-best@routing=natural" \
  --cmp logs/nv_cmp.csv --repeats first --plateau-pct 1 --tie-pct 1 --md logs/frontier.md
```

- `compare.py` puts each cell next to the expected band of the harness's
  model (`model/`), with a verdict. `frontier.py` draws the frontier per
  format and workload (give FP8 arms `@routing=uniform_random`).
- `watch.sh JOB TAG` follows host 0's log and stops at the first event that
  needs attention; `cdk job sync-outputs JOB` fetches every host's logs after
  the job.
- `analysis/regen_published.sh DIR` rebuilds the dashboard's points from the
  two dashboard jobs' logs and checks them against the committed
  `q38pb-points.json` byte for byte.

## Publishing to a cdk dash

A cdk dash charts one point per job, so each point is a small CPU job
(`q38pb-publish`) whose payload is one entry of a points file written by
`analysis/mk_points.py`. Publish a rerun under series and a dash of your own:
the dashboard's sheets select the tags `qwen-38-max-prefill-{w1,w2}-nvfp4-16c-pp4pcp8`
and `qwen-38-max-prefill-{w1,w2}-fp8-32c`. After the compare step, for one arm
and workload:

```bash
S=my-q38-prefill-{wl}-nvfp4-16c
python3 -I analysis/mk_points.py --results logs/nv-results.txt --watch logs/nv-h0.log \
  --cmp logs/nv_cmp.csv --commit 430ba877060254ed3e9e42d1dec90bec96c2ea2d --branch yinlin/q38-max-baseline \
  --overlay-tgz ~/q38pb-map/overlay/src-q38pf-430ba8770.tgz \
  --select "pp4pcp8-best=$S@routing=natural" --workloads w1 --concs 12,16,20,32 \
  --points logs/my-points.json
cp logs/my-points.json "$R/recipes/experimental/torchtpu-vllm/q38pb/q38pb-points.json"
cd "$R" && CDK_ROOT_DIR=$R cdk job create q38pb-publish POINT=my-q38-prefill-w1-nvfp4-16c-c12 \
  -t my-q38-prefill-w1-nvfp4-16c -l 900 --active-deadline-seconds 600
cdk dash create --sheet my-q38-prefill-w1-nvfp4-16c \
  --chart 'x:metrics.mean_ttft_ms;y:metrics.new_token_throughput_per_chip;order_by:metrics.mean_ttft_ms'
```

Write a new points file rather than the committed one: a cell already in the
file counts as a repeat and adds no point. `cdk job create q38pb-publish` with
no valid `POINT` lists the file's keys; `cdk job desc <id>` shows a publish's
payload.

## Safety checks

- In the job: the image must be main 33c2fc151 and the overlay must change
  exactly the files of `tools/expected_ovdiff.main.txt`; vLLM, jax, torch_tpu
  and libtpu must be the expected versions; `tools/q38pb_plan.py` validates
  every arm (layout fits the slice, every `MOE_*`, `TPU_MOE_*`, `TPU_PP_*` or
  `TPU_PCP_*` variable is read by the overlay, FP8 on 16 chips refused).
- Per arm, before any timed cell: fused EP MoE v2 must arm in the
  checkpoint's format with no layer falling back, and every pipeline stage of
  several hosts must be a box of chips (`NODE_ORDER=auto` or no order: the
  arm restarts once in a working order; an explicit order ends the arm).
- In `launch.sh`: the recipe must render, every map-dir file the job names
  must exist, the overlay gate runs locally (`SKIP_LOCAL_OVGATE=1` skips it),
  and a second q38pb job on the same slice size is refused.

## Other runs

`launch.sh SLICE` creates a `q38pb-prefill` job with any arms; the arm syntax
(`LAYOUT[@LABEL][@KEY=VALUE...]`) and every value are described in
`q38pb-prefill.libsonnet` and `tools/q38pb_plan.py`:

```bash
export Q38PB_MAPDIR=~/q38pb-map Q38PB_RECIPES=~/cloud-devkit-recipes
docs/qwen38-baseline/prefill/launch.sh 4x4 \
  ARMS='pp4pcp8@fl@TPU_PP_STEP_FLOOR=1@CONCS=8,16 pp4pcp8@base@CONCS=8,16'
```

Another tree needs its own map-dir (`make_mapdir.sh --commit C`), whose
overlay only `launch.sh SLICE` runs.

## Files

| File | Role |
| --- | --- |
| `make_mapdir.sh` | Builds the map-dir: overlay, gate list, tools, models, wheels (sha256-checked) |
| `cdk-recipes/recipes-entries.yml` | The four recipes' entries for a cdk-recipes `recipes.yml` |
| `cdk-recipes/.../q38pb/q38pb-prefill.libsonnet`, `q38pb-prefill.exos.sh` | The recipe and its container script |
| `cdk-recipes/.../q38pb/q38pb-prefill.exos.jsonnet` | `q38pb-prefill`: every value from the job |
| `cdk-recipes/.../q38pb/q38-prefill-nvfp4.exos.jsonnet`, `q38-prefill-fp8.exos.jsonnet`, `q38pb-measured.libsonnet` | The presets and the values they fix |
| `cdk-recipes/.../q38pb/q38pb-publish.jsonnet`, `q38pb-points.json` | One dashboard point per job, and the published points |
| `models/*/config.json` | The dummy checkpoints' configs |
| `tools/` | Runs in the job: planner, placement, prompt generators, client, steady-window summary, overlay gate |
| `launch.sh`, `active_jobs.sh`, `getlog.sh`, `watch.sh` | Create a job after the local checks, list active jobs, fetch host 0's log, watch a job |
| `model/` | `compare.py` and its tables |
| `analysis/` | Frontier, dashboard payloads, regeneration of the published points |
| `test/` | Dry run against a mock server and checks of the tools |
