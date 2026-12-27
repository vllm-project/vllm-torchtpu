# Runner Host-Path & Worker GC Optimizations

At high decode concurrency, host CPU overhead in `TPUModelRunner` and `TPUWorker` can exceed TPU step time and starve the accelerator. This guide records the design rationale for the opt-in host-path switches configured via `--additional-config`:

## Lockstep Worker Gen-2 GC (`tpu_gc_worker`)

Without coordination, each TP/EP worker triggers automatic CPython generation-2 garbage collection on independent steps, stalling peer ranks at the next collective. When `tpu_gc_worker: true` is set under `async_scheduling`:

- At warmup end (immediately after `vllm.utils.gc_utils.freeze_gc_heap()`), the worker raises the generation-2 GC threshold to `1000` so unscheduled collections become rare.
- Pure-int `output_token_ids` and `prompt_token_ids` lists of newly admitted requests are untracked via `vllm.utils.gc_utils.gc_untrack` so cyclic GC skips scanning large token buffers.
- Every `2000` steps on the main thread (covering active `sample_tokens`, PP intermediate stages, and idle DP-EP `execute_dummy_batch` steps), all ranks invoke `gc.collect(2)` in lockstep so pauses overlap.

## Stage Timing Mode (`tpu_stage_timing_mode`)

`RunnerStageTiming` normally allocates, records, and polls a pair of `TpuEvent` objects per runner stage. Setting `tpu_stage_timing_mode` to `"cpu"` keeps host CPU samples without `TpuEvent` overhead; setting `"off"` disables stage timing completely.

## Serialized Copy Wait (`tpu_serialize_copy_wait`)

Under async scheduling, both the async-output thread (`get_output`) and the worker main thread (`_modify_prev_results`) can call `AsyncTPUCopyState.wait()` on the same in-flight D2H copy concurrently. Setting `tpu_serialize_copy_wait: true` guards `_wait()` with a per-state lock so only one thread enters `copy_ready_event.synchronize()`.

## Fused Post-Forward Async-Spec Prep (`tpu_postfwd_fused`)

Under async speculative decoding, each chunk normally dispatches three separate small compiled programs (`compiled_subtract_rejected_packed`, `_substitute_placeholder_token`, and `compiled_extract_draft_token_ids`). Setting `tpu_postfwd_fused: true` fuses all three into `compiled_subtract_substitute_extract` for warmed shapes and falls back to separate calls for unwarmed serving shapes without staging redundant substitution indices.

## Speculative Block-Edge GDN Seed Staging (`tpu_l6_seed_spec`)

Under async speculative decoding with Mamba/GDN state alignment, a request whose optimistic end position crosses a single block edge (`low -> low + 1`) normally stalls `_collect_mamba_state_seed_copies` on `previous.wait_for_copy()`. Setting `tpu_l6_seed_spec: true` stages the seed copy to `block(low + 1)` speculatively and resolves the true column on a subsequent step once the D2H copy has landed.

