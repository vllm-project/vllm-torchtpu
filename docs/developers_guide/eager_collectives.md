# Eager Collectives on TPU

## Why eager collectives can mispair

vllm-torchtpu sets `TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false`
in `src/sitecustomize.py`, before `torch_tpu` loads, and again in
`src/vllm_torchtpu/env_override.py`. Because the flag is global for both eager
and compiled execution, leaving it at its default inserts Dynamo graph breaks
around c10d functional collectives, which prevents vLLM's compiled
tensor-parallel graphs from tracing as full graphs.

With that flag off under `torch_tpu`'s deferred eager execution
(`DEFER_AND_FUSE`), an eager collective is fused into the deferred graph that
produced its input. When ranks execute different eager ops before the
collective — for example, data-parallel vision encoders where each TP rank
encodes a different share of images, pads a smaller batch, or encodes nothing —
each rank's collective lands in a different device program. The ranks then fail
to pair on the collective, causing hangs, wrong outputs, or compile-time HBM
OOMs.

## Isolating an eager collective

Use `isolated_collective`, `isolated_all_gather`, or `isolated_all_reduce` in
`src/vllm_torchtpu/distributed/collectives.py` whenever an eager collective
follows rank-divergent work:

1. **Input buffer (`fresh_buffer`)**: when `copy_input=True` (the default, used
   by `isolated_all_gather` and `isolated_all_reduce`), the helper copies the
   input into a fresh buffer of its own shape so views or aliased storage do not
   carry rank-specific layout dependencies. Callers that already allocate a
   dedicated buffer of the exact shape (such as
   `MMEncoderManager._gather_dp_outputs`) can pass `copy_input=False`.
2. **Pre-collective sync**: `synchronize_tensors(materialized, wait=True)`
   flushes each rank's local eager graph before entering the collective.
3. **Collective**: runs as a standalone device program with the same shape on
   every rank.
4. **Post-collective sync**: `synchronize_tensors(output, wait=True)` forces
   every rank — including idle ranks that later discard the result — to execute
   the collective before moving on.

When `torch.compiler.is_compiling()` is true, `isolated_collective` skips
`fresh_buffer` and both `synchronize_tensors` calls (which cannot be traced
under `fullgraph=True`) and invokes the collective directly.

## Removal path

Migrating compiled TP graphs to `torch_tpu`'s `spmd_safe` (available in
`torch_tpu` 0.2.0; tracked in
[google-pytorch/torch_tpu#7267](https://github.com/google-pytorch/torch_tpu/issues/7267))
lets vllm-torchtpu leave `TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS`
at its default everywhere it sets it: `src/sitecustomize.py` and
`src/vllm_torchtpu/env_override.py` at runtime, plus the test setup
(`tests/conftest.py` and the multichip worker helpers such as
`tests/distributed/tpu_test_utils.py`). `torch_tpu` then materializes eager
collectives automatically, and callers can drop the eager isolation wrappers.
