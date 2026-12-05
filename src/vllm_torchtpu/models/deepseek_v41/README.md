# DeepSeek-V4.1 (`deepseek_v41`)

TPU model directory for the DeepSeek-V4.1 checkpoints (`DeepseekV41ForCausalLM`),
such as `deepseek-ai/DeepSeek-V4.1-Flash`.

- **Support tier**: `Experimental`
- **Owners**: `@yuyanpeng-google`, `@fro11o`, `@wenqini`
- **Tracking issue**:
  [#2001](https://github.com/vllm-project/vllm-torchtpu/issues/2001)

The directory is not listed in `MODEL_DIRECTORIES` yet, so plugin load never
imports it. A later change adds `register()`, which registers
`DeepseekV41ForCausalLM` and the config hook `config.TPUDeepseekV41Config`,
which runs vLLM's DeepSeek-V4 config checks and then the serving policy below.

## Serving Policy

The policy is chosen per deployment with `--additional-config`, for example
`--additional-config '{"deepseek_v41": {"execution": "ced", "moe": "fused_ep_w4a8"}}'`.
The config hook checks it against the rest of the config and writes the
resolved policy back, defaults included, so it is part of vLLM's config hash
and of the copy the engine core and the workers receive. The policy is the only
MoE selector for this model: the hook refuses any `--moe-backend` other than
`auto`, and under `moe=gmm` it refuses `USE_MOE_FUSED_EP_KERNEL` and
`MOE_FUSED_EP_KERNEL_IMPL`.

| Field | Values | Default |
| --- | --- | --- |
| `execution` | `full`: every layer runs over every token of the step. `ced`: causal encoder-decoder, the decoder layers replay only the rows the step needs (refuses `--no-swa-bounded-replay` with prefix caching, and prefill context parallelism). | `full` |
| `moe` | `gmm`, or `fused_ep_w4a8`: fused EP MoE with W4A8 experts (needs `--enable-expert-parallel` and FP4 expert weights). | `gmm` |

## Directory Layout

Each entry is added by the first change that needs it:

- `config.py`: the serving policy and its config checks.
- `kernels/`: DeepSeek-V4.1 JAX and Pallas kernels (attention preprocessing,
  CSA2 attention, cache writers, hyper-connection mixing, DSpark sampling).
- `adapter/`: the PyTorch-to-JAX op bridges of the hyper-connection mixing.
- `ops/`: stateless PyTorch helpers (RoPE, FP8 activation quantization,
  RMSNorm).
- `upstream_bindings.py`: binds TPU implementations into reused vLLM code.
- `experimental/`: kernels and features still being measured, selected by a
  model plan; they move to the top level once their end-to-end results are
  validated.

The compile cache key covers every `kernels/`, `ops/` and `adapter/` directory
under `vllm_torchtpu/models/`.

## Production Configs

| Config | Layout | Current entry |
| --- | --- | --- |
| C1: interleaved | DeepSeek-V4.1-Flash, 1 host (4 TPU v7x chips, 8 devices), TP1 / DP8 + EP, `execution=ced`, `moe=fused_ep_w4a8` | None yet: the serving config comes with registration |
