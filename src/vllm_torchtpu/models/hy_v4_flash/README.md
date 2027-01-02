# Tencent Hy4-Flash (`hy_v4_flash`)

Self-contained TPU model directory for the text backbone of
[`tencent/Hy4-flash-FP8`](https://huggingface.co/tencent/Hy4-flash-FP8)
(`HYV4FlashForConditionalGeneration`, `model_type: hy_v4_flash`) and its DFly
drafter, measured on a Cloud TPU v6e-8.

- **Support tier**: `Experimental`
- **Owners**: `@OswaldHe`
- **Tracking issue**: TODO(OswaldHe): link the tracking issue.
- **Modalities**: text only. The checkpoint's vision tower (`vit.*`) isn't
  loaded.

[`docs/reports/hy4_flash_tpu_v6e.md`](https://github.com/OswaldHe/vllm-torchtpu/blob/hy4-flash-v6e/docs/reports/hy4_flash_tpu_v6e.md)
reports the measurements: the Pareto frontier of throughput against
interactivity, each optimization's gain, the SparseCore work, the changes to
the speculation algorithm, a device profile and the serving cost.

## Directory Layout

- `config.py`, `entry.py`, `settings.py`: the checkpoint's config class, the
  config hook that rejects unsupported configurations before the weights
  load, and the model's settings ([Settings](#settings)).
- `model.py`, `attention.py`, `engram.py`: the model. Hyper-connection
  residual streams, gated MLA with sinks (sliding-window layers and DSA
  layers that attend to the groups IndexPool selects), latent MoE layers
  with FP8 routed experts, and Engram's hashed n-gram embeddings, whose
  tables stay in host memory.
- `all_reduce.py`, `sequence_parallel.py`: the tensor-parallel collectives,
  and the split of the residual streams across the ranks.
- `dfly_config.py`, `dfly.py`, `dfly_proposer.py`, `dfly_route.py`,
  `dfly_memory.py`, `tree.py`, `vocab_verify.py`: the DFly drafter and its
  proposer, draft skipping, the optional token memory, the second draft
  path, and verification from the LM head's vocabulary shards.
- `hooks.py`, `param_bank.py`: this model's implementation of the
  shared-core runner hooks, and the stacking of small per-layer tensors.
- `kernels/`: the model's own Pallas kernels: MLA over the paged FP8 cache,
  IndexPool on the TensorCore and on the SparseCores, the iHC mix, Engram's
  hash, row reads and update, KV compaction and the token memory search on
  the SparseCores.
- `ops/`: Torch-to-JAX custom-op bridges for those kernels and for the
  shared kernels the model calls.

The compile cache key covers `kernels/` and `ops/` by discovery, and
`hooks.register_cache_key` adds `param_bank.py`. The model's settings are
in the key through `additional_config`.

Statements in this directory's comments about XLA's scheduling, memory
layouts and timings are observations from xprof traces and timings of this
model on a Cloud TPU v6e-8 with the pinned `libtpu`.

## Serving

On a TPU v6e-8:

```bash
TPU_SPARSE_MLA_NOPE_LAYOUT=tensorcore TPU_SPARSE_MLA_ROPE_LAYOUT=tensorcore \
LIBTPU_INIT_ARGS=--xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment=true \
USE_MOE_SPARSE_CORE=0 TPU_MOE_SKIP_PADDED_TOKENS=1 ONEHOT_MOE_PERMUTE_THRESHOLD=1024 \
vllm serve tencent/Hy4-flash-FP8 \
  --tensor-parallel-size 8 --enable-expert-parallel --enable-ep-weight-filter \
  --kv-cache-dtype fp8 \
  --speculative-config '{"method": "dfly", "num_speculative_tokens": 7}' \
  --additional-config '{"hy4_flash": {"profile": "chat", "dfly_weights": "hidden_correction_k7.safetensors"}}' \
  --max-model-len 34816 --max-num-batched-tokens 1024 --max-num-seqs 256
```

- The two layout variables are required. The model's kernels read and write
  the sparse-MLA caches in the TensorCore layout only.
- With the `LIBTPU_INIT_ARGS` flag, XLA schedules TensorCore work between the
  start and the end of a SparseCore call. Without it, the config hook logs
  one warning and the SparseCore settings that need the overlap stay off.
- `--speculative-config` runs the checkpoint's DFly drafter: five decoder
  layers that share the target's embedding, LM head and KV caches.
  `num_speculative_tokens` is 5 (the checkpoint's block) to 7. The
  `dfly_memory` setting below allows up to 13.
- `examples/hy4_flash_chat.py` is an interactive chat client for the server.

### Settings

The model's settings are one section of `--additional-config`
(`settings.py`). Every key is optional.

| Key | Value | Effect |
| :--- | :--- | :--- |
| `profile` | `"chat"` or `"agent"` | The settings of one column of the table below. Without it the server runs the base column. |
| `dfly_weights` | path | A safetensors file of DFly tensors that replace the checkpoint's. |
| `dfly_memory` | bool, default false | Adds the drafter's token memory and allows 8 to 13 draft tokens per step. Needs a profile. |
| `dfly_dump` | path prefix | Each step appends its drafter slot states there, as training data for [`scripts/hy4_flash_train_dfly_correction.py`](https://github.com/OswaldHe/vllm-torchtpu/blob/hy4-flash-v6e-staging/scripts/hy4_flash_train_dfly_correction.py). |
| `debug` | object | Switches for measurements (`settings.DEBUG_KEYS`). |

| Setting | Base | `chat` | `agent` |
| :--- | :--- | :--- | :--- |
| Residual streams split across the TP ranks in steps of 512 tokens or more | off | on | on |
| Drafts with a low estimated chance of acceptance skip verification | off | on | on |
| A second draft path at concurrency 1, up to 4,096 tokens of context | off | on | off |
| Sliding-window layers keep only their window in the KV cache | off | off | on |
| Each DSA layer's KV cache split by token across the TP ranks | off | off | on |
| IndexPool keys stored as FP8 | off | off | on |

The `agent` profile is for multi-turn sessions with prefix caching. It
serves `--max-model-len 131072` with `--enable-prefix-caching` and, to keep
more sessions than the HBM holds, a host KV store
(`--kv-transfer-config` with `TPURaidenOffloadingConnector`).

### Retrained drafter correction

The checkpoint trains the drafter for five drafts per step. For seven, a
retrained `DFlyHiddenCorrection` (47M parameters; the drafter's layers, the
embedding and the LM head are the checkpoint's) raises the accepted drafts
per step. It is published as
[OswaldHe123/hy4-flash-drafter](https://huggingface.co/OswaldHe123/hy4-flash-drafter)
on Hugging Face: download `hidden_correction_k7.safetensors` (SHA-256
`4ee0e1fd04f4ac208fccd88be885b6b82d55e6b559dff0d8fe28c7109cdc1cda`) and pass
its path as `dfly_weights`. Greedy outputs can change with it: with only this
file swapped, 127 of 160 test prompts gave identical outputs at concurrency 1.
[`scripts/hy4_flash_train_dfly_correction.py`](https://github.com/OswaldHe/vllm-torchtpu/blob/hy4-flash-v6e-staging/scripts/hy4_flash_train_dfly_correction.py) trains one from a `dfly_dump`.

## Production Configs

| Config | Layout | Current entry |
| --- | --- | --- |
| Chat | Hy4-flash-FP8, 1 host (8 TPU v6e chips), TP8 + EP, DFly with 7 drafts, no prefix caching | `HY4_MODE=chat` [`scripts/hy4_flash/serve_hy4.sh`](https://github.com/OswaldHe/vllm-torchtpu/blob/hy4-flash-v6e-staging/scripts/hy4_flash/serve_hy4.sh) |
| Agent sessions | Hy4-flash-FP8, 1 host (8 TPU v6e chips), TP8 + EP, DFly with 7 drafts, prefix caching, host KV store | `HY4_MODE=agent` [`scripts/hy4_flash/serve_hy4.sh`](https://github.com/OswaldHe/vllm-torchtpu/blob/hy4-flash-v6e-staging/scripts/hy4_flash/serve_hy4.sh) |

[`scripts/hy4_flash/`](https://github.com/OswaldHe/vllm-torchtpu/tree/hy4-flash-v6e-staging/scripts/hy4_flash) holds the smoke test, the accuracy harness and the
benchmark drivers behind the report, and its README maps each result to its
script.

## Limitations

- Tested on TPU v6e-8 with TP8 and expert parallelism only. No pipeline,
  data or context parallelism.
- DFly is the only speculative method. Its drafts are greedy, and its
  confidence head isn't loaded.
- A prefix cache hit covers whole 1,024-token KV blocks, so a hit recomputes
  up to 1,023 tokens of the cached context.
- The second draft path doesn't run with `--max-model-len 131072`: serve
  long contexts with the `agent` profile, or add
  `"debug": {"dfly_tree": false}` to the `chat` profile.
- The IndexPool caches live outside the MLA KV cache spec. The
  `kv_cache_budget` runner hook sets aside their share. The host KV store
  moves them with their blocks; disaggregated serving doesn't cover them.

## Coordination

Changes that need hooks in shared core directories (`runner/`, `layers/`,
`kernels/`, `offload/`) land first as standalone shared PRs.
