# Qwen3.8-2.4T decode harness

Scripts that serve Qwen3.8-2.4T with native `vllm serve` on a multi-host TPU
slice and measure decode throughput. The numbers measured with them, and how
they are counted, are in `src/vllm_torchtpu/models/qwen3_5/README.md`, section
"Decode baseline".

## Requirements

- libtpu 0.0.56.dev20261229 or newer; the branch pins it in `pyproject.toml`.
  On libtpu 0.0.50 the SparseCore MoE dispatch hangs in warmup at 16 EP
  members (DP16 x TP4).
- The same tree, Python environment and model directory on every host, and
  `numactl` (the server runs under `numactl --interleave=all`).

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

## Run

On every host, with the same values (`<host-rank>` is the host's index in
`NATIVE_HOST_IPS`):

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

`bench_sweep.py` reads `NATIVE_BENCH_DATASET` (from `make_prompts.py`) even
when `BENCH_PROMPTS_NPZ` replaces the prompts.

## Measured arms

32 chips on 8 hosts (`LAYOUT=dp16tp4`: DP16 x TP4, EP64), 26 requests per
engine, MTP with 3 draft tokens. The arm env with dummy weights (FP8 or NVFP4,
as the config at `MODEL_PATH` says):

```text
EXPERT_BLOCK=256 TPU_MOE_SKIP_PADDED_TOKENS=1 EXCH_CFG=1 A2A_SC_OFFLOAD=1 DFP=1
TPU_GDN_TWO_SLOT_CKPT=1 EMBED_SHARD=ep LM_HEAD_HIDDEN_MAJOR=cfg VP_SAMPLING=all
EXTRA_LIBTPU_ARGS=--xla_mosaic_unsafe_allow_multicore_remote_dma=true
EMBED_ROWS=cfg MODEL_PLAN=qwen3.8-2.4t-decode MNBT=104
BENCH_TEMPERATURE=0.7 BENCH_TOP_P=0.8 BENCH_TOP_K=20
```

- `MNBT` is 4 x the requests per engine (a verify token and 3 drafts each).
- This tree reads no `TPU_GDN_TWO_SLOT_CKPT`: the `qwen3.8-2.4t-decode`
  profile turns on two-slot GDN checkpoints (feature `gdn_two_slot_ckpts`).
- The runs also set `VLLM_ENGINE_READY_TIMEOUT_S=5400` for the first boot's
  compiles (`env.sh` defaults to 1800).

The real FP8 checkpoint adds:

```text
WEIGHTS=real KV_MODE=normal LOAD_FORMAT=runai_streamer TOKENIZER=<local dir>
TPU_EXPERT_PLACEMENT=<this dir>/placements/placement-ep64-q38fp8.json
BENCH_PROMPTS_NPZ=<npz> BENCH_WARM=1 BENCH_INPUT=129025 BENCH_OUTPUT=4096
```

- `LOAD_FORMAT=runai_streamer` streams a `gs://` checkpoint at `MODEL_PATH`;
  `TOKENIZER` then names a local copy of its tokenizer.
- `BENCH_PROMPTS_NPZ` comes from `build_mmlu_prompts.py` (`PROMPT_SEED=7`: the
  held-out set). `BENCH_WARM=1` fills the prefix cache before the timed pass;
  129,025 tokens are 336 blocks of 384 plus the one token a warm prompt
  recomputes.
- The placement was built with `python -m
  vllm_torchtpu.tools.build_expert_placement --ep-size 64` from the routing
  counts that `MOE_COUNTS=1` records on the counted MMLU set
  (`build_mmlu_prompts.py` without `PROMPT_SEED`) at 26 requests per engine.
