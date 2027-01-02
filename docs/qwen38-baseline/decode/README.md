# Qwen3.8-2.4T decode harness

Scripts that serve Qwen3.8-2.4T with native `vllm serve` on a multi-host TPU
slice and measure decode throughput. The numbers measured with them, and how
they are counted, are in `src/vllm_torchtpu/models/qwen3_5/README.md`, section
"Decode baseline".

## Requirements

- libtpu 0.0.56.dev20261229 or newer; the branch pins it in `pyproject.toml`.
- The measured stack: vLLM 0.34.0, torch 2.13.0, torch_tpu 0.3.0, jax 0.12.0
  (the image the recipes name).

## Files

| File | Runs on | Role |
| --- | --- | --- |
| `hillclimb/serve_sweep.sh` | every host | Starts the host's `vllm serve`; maps the switches below to server flags, `--additional-config` keys and environment variables |
| `env.sh` | every host, sourced by `serve_sweep.sh` | Base environment: host list, slice topology for 1, 4, 8 or 16 hosts, libtpu flags, vLLM settings |
| `hillclimb/layout.sh` | every host, sourced by `serve_sweep.sh` | Engine layout from `LAYOUT`, `--max-num-seqs` (`GLOBAL_SEQS` / engines) and compile sizes |
| `synthetic_decode_connector.py` | every host, loaded by the server | KV connector of `KV_MODE=synthetic` (dummy weights): allocates real KV blocks and skips the prompt compute |
| `hillclimb/bench_sweep.py` | one client | Drives the timed run against every API server; writes `<stage>.summary.json` under `NATIVE_BENCH_OUTPUT_DIR` |
| `hillclimb/arm_result.py` | one client | One `RESULT` line from that summary and host 0's server log |
| `make_prompts.py` | once | Substitute token-id prompts for `NATIVE_BENCH_DATASET` |
| `hillclimb/build_mmlu_prompts.py` | once | MMLU token-id prompts for `BENCH_PROMPTS_NPZ` (real weights) |
| `placements/placement-ep64-q38fp8.json` | every host | Expert placement for `TPU_EXPERT_PLACEMENT` (real FP8 weights, EP64 only) |
| `make_mapdir.sh` | once | Builds the map dir of the cdk recipes |
| `cdk-recipes/` | cdk | The cdk recipes of the baseline rows (`recipes/`, laid out as in a cdk-recipes checkout) and their `recipes.yml` entries |

## Reproduce with cdk

On Exos tpu7x slices, from the root of this repository, with `R` the path of a
cloud-devkit-recipes checkout from 2026-12-17 or later:

```bash
C=docs/qwen38-baseline/decode/cdk-recipes
mkdir -p "$R/recipes/experimental/torchtpu-vllm"
cp -r "$C/recipes/experimental/torchtpu-vllm/q38-decode" "$R/recipes/experimental/torchtpu-vllm/"
sed '/^#/d' "$C/recipes-entries.yml" >> "$R/recipes.yml"
docs/qwen38-baseline/decode/make_mapdir.sh HEAD ~/q38-decode-map  # about 250 MB, read from gs://cloud-devkit
cd "$R" && CDK_ROOT_DIR=$R cdk job create --cluster cdk-tpu-exos --pending-timeout-seconds 3600 \
  --map-dir ~/q38-decode-map:server:/root/inputs <recipe and values>
```

| README row | Recipe and values | Arms (arms of the README's job) |
| --- | --- | --- |
| NVFP4, dummy weights, 16 chips | `q38-decode-nvfp4` | R208 (R208h) |
| NVFP4, dummy weights, 32 chips | `q38-decode-nvfp4 CHIPS=32` | N26 (N26h) |
| FP8, dummy weights, 32 chips | `q38-decode-fp8` | F26 (F26h) |
| FP8, real weights, 32 chips | `q38-decode-fp8` | R26ho, R26ho2 (R26hho, R26hho2); the row is their mean |

The two NVFP4 rows run on different slices, so they take two jobs; `WEIGHTS=dummy`
or `WEIGHTS=real` after `q38-decode-fp8` runs one FP8 row. `WORKLOAD=8k1k` runs
the dummy-weight rows with 8,192-token inputs (arms R208k8, N26k8, F26k8). Host 0's pod log has
one `RESULT` line per arm. Dummy weights: `tok_s_chip` is the "1 token/step"
column and `tpot_ms` the Step column. Real weights: `tok_s_chip` is the
committed tok/s/chip column and the TPOT column is `steady.amortized_tpot_ms`
in the arm's `<arm>.summary.json`; over the same steady window (`first` + 2 s
to `last` - 2 s of the request files under `benchmarks/`), Step = window x
requests / stream events, and "1 token/step" = requests / Step / chips.

`q38-decode-fp8` streams the real checkpoint from
`gs://cloud-devkit/ckpt/hf/Qwen/Qwen3.8-2.4T-A95B-FP8` (a copy of Hugging Face
`Qwen/Qwen3.8-2.4T-A95B-FP8`) with the Exos runner's credentials.

## Run without cdk

On every host, with the same tree, Python environment, model directory and
values (`numactl` installed; `<host-rank>` is the host's index in
`NATIVE_HOST_IPS`). `make_mapdir.sh` provides the inputs: `model/dummy-92L-nvfp4`
and `model/dummy-92L-fp8` (`MODEL_PATH` for dummy weights), `model/fp8-tokenizer`
(`TOKENIZER`) and `prompts/*.npz` (`BENCH_PROMPTS_NPZ`). For real weights,
`MODEL_PATH` is the `gs://` path above (`LOAD_FORMAT=runai_streamer`) or a local
copy of the Hugging Face repository.

```bash
export NATIVE_HOST_IPS=<host0>,<host1>,...  # in rank order
export MODEL_PATH=<checkpoint dir>  # config.json and tokenizer suffice for dummy weights
export LAYOUT=dp16tp4 GLOBAL_SEQS=416 MTP_K=3 KV_BYTES=47167045632
env <arm env> bash hillclimb/serve_sweep.sh <host-rank>
```

Once every API server answers `/health`, from one client:

```bash
export NATIVE_HOST_IPS=... LAYOUT=dp16tp4 GLOBAL_SEQS=416
NATIVE_BENCH_DATASET=prompts.json NATIVE_BENCH_OUTPUT_DIR=out env <arm env> \
  python3 hillclimb/bench_sweep.py --stage arm \
    --input 131072 --output 1024 --arrival-interval 0.25
python3 hillclimb/arm_result.py --arm arm --chips 32 \
  --summary out/arm.summary.json --log server-h0.log
```

The 16-chip row runs on 4 hosts with `LAYOUT=dp8tp4 GLOBAL_SEQS=208` and
`--chips 16`. `bench_sweep.py` needs `NATIVE_BENCH_DATASET` (from
`make_prompts.py`) also when `BENCH_PROMPTS_NPZ` supplies the prompts.

## Arm environment

DP16 x TP4 (EP64) on 32 chips or DP8 x TP4 (EP32) on 16 chips, 26 requests per
engine, MTP with 3 draft tokens. With dummy weights (FP8 or NVFP4, as the
config at `MODEL_PATH` says):

```text
EXPERT_BLOCK=256 TPU_MOE_SKIP_PADDED_TOKENS=1 EXCH_CFG=1 A2A_SC_OFFLOAD=1 DFP=1
TPU_GDN_TWO_SLOT_CKPT=1 EMBED_SHARD=ep LM_HEAD_HIDDEN_MAJOR=cfg VP_SAMPLING=all
EXTRA_LIBTPU_ARGS=--xla_mosaic_unsafe_allow_multicore_remote_dma=true
EMBED_ROWS=cfg MODEL_PLAN=qwen3.8-2.4t-decode MNBT=104
BENCH_TEMPERATURE=0.7 BENCH_TOP_P=0.8 BENCH_TOP_K=20 VLLM_ENGINE_READY_TIMEOUT_S=5400
```

`MNBT` is 4 x the requests per engine (a verify token and 3 drafts each).

The real FP8 checkpoint adds:

```text
WEIGHTS=real KV_MODE=normal LOAD_FORMAT=runai_streamer TOKENIZER=<local dir>
TPU_EXPERT_PLACEMENT=<this dir>/placements/placement-ep64-q38fp8.json
BENCH_PROMPTS_NPZ=<npz> BENCH_WARM=1 BENCH_INPUT=129025 BENCH_OUTPUT=4096
```

- `LOAD_FORMAT=runai_streamer` streams a `gs://` checkpoint at `MODEL_PATH`;
  `TOKENIZER` names a local copy of its tokenizer.
- `BENCH_PROMPTS_NPZ` comes from `build_mmlu_prompts.py` with `PROMPT_SEED=7`
  (a second random draw of MMLU items) over MMLU's original `data.tar`
  (https://people.eecs.berkeley.edu/~hendrycks/data.tar, sha256
  `bec563ba4bac1d6aaf04141cd7d1605d7a5ca833e38f994051e818489592989b`);
  `BENCH_WARM=1` fills the prefix cache before the timed pass.
- The placement comes from `python -m vllm_torchtpu.tools.build_expert_placement
  --ep-size 64` over the routing counts that `MOE_COUNTS=1` records on the
  counted MMLU set (`build_mmlu_prompts.py` without `PROMPT_SEED`) at 26
  requests per engine.
