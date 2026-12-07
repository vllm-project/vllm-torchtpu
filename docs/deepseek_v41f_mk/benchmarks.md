# DeepSeek-V4.1-Flash megakernel benchmarks on TPU v7x

This guide reproduces the AgentX serving results and the decode step-time,
prefill-time and accuracy measurements of the DeepSeek-V4.1-Flash megakernel
on one TPU v7x host; [README.md](README.md) describes the megakernel itself.
It covers two engines:

- **megakernel**: TP8; decode and prefill run as megakernels.
- **stock**: vLLM-TorchTPU's own DeepSeek-V4.1 model, TP1 x DP8 with expert
  parallelism; this is the reference.

The scripts are in [`scripts/dsv41f_mk_bench/`](../../scripts/dsv41f_mk_bench).

## Setup

**Hardware.** One TPU v7x host in a 2x2x1 slice: 4 chips, 8 TensorCores.

### Code

Run every script from a checkout of this repository. Each engine needs its
own environment: install vLLM-TorchTPU with vLLM as described in the
[README](../../README.md), at these commits.

| Engine | vLLM-TorchTPU | vLLM |
|---|---|---|
| megakernel | this repository, with this guide | `v0.31.1rc0` (`e37e51dd246cf421c554e7d6f53e178e3fd29085`) |
| stock | branch `epic/dsv41` at `9331ce12d887e648c4712d505ab71b30e9a3e920` | same |

Both environments use Python 3.12 with:

| Package | Version |
|---|---|
| torch (CPU) / torch_tpu | 2.13.0 / 0.2.0 |
| jax / libtpu | 0.11.2 / 0.0.50 |
| runai-model-streamer | 0.17.3 |
| transformers / huggingface_hub | 5.18.0 / 2.5.0 |
| aiohttp / pandas / pyarrow | 3.14.5 / 3.1.1 / 26.0.1 |

The clients below run in the megakernel environment.

### AgentX tools

These are needed for AgentX runs only.

- **Rust API frontend.** Build vLLM's frontend binary from the vLLM commit
  above. The build needs a Rust toolchain, OpenSSL and the environment's
  Python 3.12.

  ```bash
  git clone https://github.com/vllm-project/vllm && cd vllm
  git checkout e37e51dd246cf421c554e7d6f53e178e3fd29085
  cd rust && cargo build --release --locked --bin vllm-rs
  export VLLM_RS=$PWD/target/release/vllm-rs
  ```

- **aiperf.** Install [aiperf](https://github.com/SemiAnalysisAI/aiperf) at
  `89b21867872a5bbc4b0676bf5005c404da5e9f94` in its own environment. On its
  first run it downloads the AgentX traces and the model's tokenizer from
  Hugging Face.

  ```bash
  git clone https://github.com/SemiAnalysisAI/aiperf && git -C aiperf checkout 89b21867
  uv venv aiperf-env --python 3.12 && uv pip install --python aiperf-env/bin/python -e ./aiperf
  export AIPERF=$PWD/aiperf-env/bin/aiperf
  ```

- **InferenceX.** Check out
  [InferenceX](https://github.com/SemiAnalysisAI/InferenceX) at
  `f8ba650b6fb1c617d910b877e0f01650da196cec`. Its result aggregation needs only
  the Python 3.11+ standard library.

  ```bash
  git clone https://github.com/SemiAnalysisAI/InferenceX && git -C InferenceX checkout f8ba650b6
  export INFERENCEX=$PWD/InferenceX
  ```

### Model and data

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash \
    --revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027 --local-dir DeepSeek-V4.1-Flash
hf download recursal/longbench-v2 --repo-type dataset \
    --revision 380536fcbe7aac4a1d3e3b6502c2abd612399231 --local-dir longbench-v2
hf download openai/gsm8k --repo-type dataset \
    --revision 740312add88f781978c0658806c59bc2815b9866 --local-dir gsm8k
export MODEL=$PWD/DeepSeek-V4.1-Flash LONGBENCH=$PWD/longbench-v2 GSM8K=$PWD/gsm8k
```

Build the decode and prefill prompts once. This writes 64 prompts each at 8K
and 128K tokens and 32 at 256K. Prompts within a set share no prefix; each 256K
prompt joins two 128K prompts.

```bash
python scripts/dsv41f_mk_bench/prepare_prompts.py --dataset-dir $LONGBENCH \
    --tokenizer $MODEL --out-dir prompts
```

Expected SHA-256 digests:

| File | SHA-256 |
|---|---|
| `prompts-8k.json` | `8430c082ef9eb17832a2f1b350a8899c7453f0cc2e034ae5a556a4787bcbad8b` |
| `prompts-128k.json` | `2e77341830242d0056cd4e40e26e91d46bcfa3efa0eeb6924014720ae42e5ee3` |
| `prompts-256k.json` | `fa92d219569ced441386434b22e1d881c2fd90a132741ad9c7ce7c38273a9347` |

## Engines

[`serve.sh`](../../scripts/dsv41f_mk_bench/serve.sh) starts either engine from
the active environment. The settings below are fixed in the script.

| | megakernel | stock |
|---|---|---|
| Parallelism | TP8 | TP1 x DP8, EP8 |
| Request cap (`MAX_NUM_SEQS`) | 16 | 8 per rank |
| HBM utilization | 0.975 | 0.85 |
| Routed experts | expert-TP: each expert split over the 4 cores of one of two groups | EP8, fused W4A8 |

Both engines also use these settings:

- KV cache and indexer cache: FP8.
- Block size 256, chunk 2048 tokens, max model length 1,048,576.
- Prefix caching and async scheduling on.
- Engram on the host.

`SPEC` selects speculative decoding:

- `real` (default): DSpark with 5 draft tokens.
- `synthetic`: DSpark with 5 draft tokens and the acceptance length fixed at
  3.51, as InferenceX AgentX prescribes. Drafts are accepted at that rate
  whatever they are, so the served text is not the model's output; use it
  for throughput and step-time measurements only.
- `none`: plain decode.

Wait for `curl -sf localhost:8000/health` to succeed before starting a client.
The first start compiles for up to an hour.

## AgentX

The workload is the InferenceX AgentX scenario: one hour of agentic coding
traces at a fixed concurrency. Start a fresh server for each run.

```bash
# megakernel; numactl spreads the server's host memory over the NUMA nodes,
# as in the reference runs
SPEC=synthetic RUST_FRONTEND=$VLLM_RS numactl --interleave=all \
    scripts/dsv41f_mk_bench/serve.sh megakernel > server.log 2>&1 &
python scripts/dsv41f_mk_bench/session_proxy.py --dp 1 &
scripts/dsv41f_mk_bench/agentx.sh results/megakernel-c8 8

# stock
SPEC=synthetic RUST_FRONTEND=$VLLM_RS scripts/dsv41f_mk_bench/serve.sh stock > server.log 2>&1 &
python scripts/dsv41f_mk_bench/session_proxy.py --dp 8 &
DP_ATTENTION=true scripts/dsv41f_mk_bench/agentx.sh results/stock-c8 8
```

The proxy pins each agentic session, and that session's subagents, to one
data-parallel rank, so its turns reuse that rank's prefix cache. With `--dp 1`
it only passes requests through; it is kept so both engines have the same
client path.

`agentx.sh` writes InferenceX's `aggregate.json` and prints the output
throughput per chip, p50 and p90 interactivity and p50 TTFT. The headline
metrics are:

- **Output tok/s per chip** (`request_metrics.throughput.per_gpu.output_tput_tps`):
  output throughput divided by 4 chips.
- **p90 interactivity** (`request_metrics.latency.intvty.p90`): 90% of requests
  reach at least this per-request output rate, in tok/s.

The reference runs cover concurrencies 4, 8, 12 and 16 for the megakernel and
4, 8 and 12 for the stock engine.

## Decode step time

Step time is the median interval between consecutive streamed token chunks
while all B requests are decoding. Each point sends a warmup wave and then a
measured wave of the same B prompts. Each wave is queued while the engine is
paused and released once all its requests are admitted, so the measured wave
decodes in lockstep from a warm prefix cache.

The client reads request admission from the server log, so every server in
this section takes `--enable-log-requests --max-log-len 0`. It pauses and
resumes the engine through the server's development endpoints, so export
`VLLM_SERVER_DEV_MODE=1` before starting the server. For example:

```bash
export VLLM_SERVER_DEV_MODE=1
SPEC=synthetic MAX_NUM_SEQS=16 scripts/dsv41f_mk_bench/serve.sh megakernel \
    --enable-log-requests --max-log-len 0 > server.log 2>&1 &
python scripts/dsv41f_mk_bench/decode_step.py --server-log server.log --prompts-dir prompts \
    --contexts 8k 128k 256k --batches 1 2 3 4 5 6 7 8 16 --dp 1 --out-dir step
```

| Measurement | Server (with `--enable-log-requests --max-log-len 0`) | Client |
|---|---|---|
| Megakernel, DSpark, B1–B16 | `SPEC=synthetic MAX_NUM_SEQS=16 serve.sh megakernel` | `--dp 1` |
| Megakernel, DSpark, B32 | `SPEC=synthetic MAX_NUM_SEQS=32 serve.sh megakernel` | `--batches 32 --dp 1` |
| Megakernel, plain decode | `SPEC=none MAX_NUM_SEQS=32 serve.sh megakernel` | `--batches 16 32 --dp 1` |
| Stock, DSpark | `SPEC=real serve.sh stock` | `--contexts 8k 128k --batches 1 2 4 8 16 32 --dp 8` |
| Stock, plain decode | `SPEC=none serve.sh stock` | `--contexts 8k 128k --batches 16 32 --dp 8` |

With `--dp 8`, request i goes to rank i mod 8.

Caveat on the DSpark rows: the megakernel rows use the fixed acceptance
length, 3.51 tokens per step. The stock rows use real drafts, which give
3.2–4.8 tokens per step on these prompts.

## Prefill time

Prefill time is the time to a one-token completion for a single prompt. The
prompt's first token is drawn at random on each run, so nothing is served from
the prefix cache. The baseline is the same engine with the prefill megakernel
off, so prompts run through the stock TP8 forward.

```bash
# prefill megakernel
SPEC=none MAX_NUM_SEQS=32 scripts/dsv41f_mk_bench/serve.sh megakernel > server.log 2>&1 &
# baseline
PREFILL=0 SPEC=none MAX_NUM_SEQS=32 scripts/dsv41f_mk_bench/serve.sh megakernel > server.log 2>&1 &

python scripts/dsv41f_mk_bench/prefill_time.py --prompts-dir prompts
```

The script times two prompts per context; the reference table shows their
mean.

## Accuracy

GSM8K, first 100 test questions, greedy decoding, up to 1024 tokens, with real
DSpark drafts:

```bash
SPEC=real MAX_NUM_SEQS=32 scripts/dsv41f_mk_bench/serve.sh megakernel > server.log 2>&1 &
python scripts/dsv41f_mk_bench/gsm8k.py --data $GSM8K/main/test-00000-of-00001.parquet \
    --tokenizer $MODEL --concurrency 1 8 16 32
```

## Reference results

The stock results were measured on branch `epic/dsv41` at
`9331ce12d887e648c4712d505ab71b30e9a3e920`.

### AgentX

The megakernel rows at concurrency 8 to 16 are one one-hour run each; the
concurrency-4 row is the mean of two. A dash means not measured.

| Concurrency | Megakernel tok/s/chip | Megakernel p90 interactivity | Stock tok/s/chip | Stock p90 interactivity |
|---:|---:|---:|---:|---:|
| 4 | 76.8 | 800 | 42.3 | 131 |
| 8 | 122.1 | 615 | 86.1 | 113 |
| 12 | 158.7 | 519 | 118.4 | 113 |
| 16 | 197.6 | 438 | – | – |

### Decode step time, DSpark (ms)

The 8K and 128K entries read megakernel / stock; stock was not measured at
256K.

| B | 8K | 128K | 256K megakernel |
|---:|---:|---:|---:|
| 1 | 2.68 / 24.36 | 3.12 / 23.21 | 3.22 |
| 2 | 3.85 / 23.00 | 4.06 / 23.09 | 4.69 |
| 3 | 5.07 | 5.62 | 6.05 |
| 4 | 5.76 / 22.47 | 6.18 / 22.44 | 6.30 |
| 5 | 6.08 | 6.31 | 7.05 |
| 6 | 6.95 | 7.23 | 7.85 |
| 7 | 7.45 | 7.72 | 8.28 |
| 8 | 7.90 / 20.83 | 8.29 / 20.83 | 8.90 |
| 16 | 12.20 / 24.76 | 12.67 / 24.99 | 14.05 |
| 32 | 16.55 / 28.71 | 17.98 / 29.15 | 20.83 |

### Plain decode step time (ms)

Entries read megakernel / stock.

| B | 8K | 128K | 256K megakernel |
|---:|---:|---:|---:|
| 16 | 4.32 / 16.78 | 4.71 / 16.80 | 6.24 |
| 32 | 6.57 / 20.04 | 7.42 / 20.34 | 8.40 |

### Prefill time (s)

| Context | Prefill megakernel | Stock TP8 forward |
|---|---:|---:|
| 8K | 0.106 | 0.247 |
| 128K | 1.400 | 3.487 |
| 256K | 2.905 | 6.986 |

### GSM8K (correct of 100)

| Requests in flight | 1 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|
| Megakernel | 98 | 98 | 99 | 98 |
