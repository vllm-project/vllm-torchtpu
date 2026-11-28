# Routed MoE kernels from the q38mm baseline tree (job j-a962ec31)

Source: the q38mm baseline tree, vllm-torchtpu HEAD 7e0a5df85413 plus its uncommitted
working-tree changes, directory `src/vllm_torchtpu/kernels/experimental/adaptive_fused_moe/`
(last commit touching it: 83702a31adfe). The job selected this path with
`MOE_FUSED_EP_KERNEL_IMPL=adaptive`, `MOE_ADAPTIVE_AG_LEAD_AXIS=1`,
`MOE_ADAPTIVE_PREFILL_RUNGS=1`, `Q38MM_MOE_SPREAD_PAD_ROWS=1` (trace ops
`adaptive_fused_moe_g64_c128_w1b3_w2b2`, `moe_v2_combine_t1024_k10_b64`).

| file | from | changes |
|---|---|---|
| host.py | host.py | `tpu_info()` (TPU7x record on CPU compile hosts), `interpret_params()` |
| kernel.py | kernel.py | imports; `swigluoai` inlined (from megablox/gmm_v2.py); `stacked_layers` (layer-stacked weights + scalar layer index); interpret mode |
| router_ops.py | router_ops.py | interpret mode |
| layer.py | layer.py | `adaptive_fused_moe`'s shard_map body as `fused_moe_local`, called inside the caller's shard_map; FP8 only, singleton token groups, identity mesh order, no Pallas plan/gather path |

Not copied: token_parallel.py, pl_plan.py, pl_token_gather.py (Q38MM_MOE_PL_GATHER off in
the job), vllm_adapter.py.

Env knobs (read at trace time): `MOE_ADAPTIVE_AG_LEAD_AXIS` (default 1),
`MOE_ADAPTIVE_PREFILL_RUNGS` (default 1 as in the job; upstream reads it at import, default 0),
`Q38MM_MOE_SPREAD_PAD_ROWS` (default 0 here: prefill chunks have no zero pad rows),
`Q38JAX_PALLAS_INTERPRET`, `Q38JAX_MOE_DENSE` (default 1: dense wire below),
`Q38JAX_MOE_CAP` (tile height / capacity, default 256 with the dense wire, else 128).

q38jax dense wire (kernel.dense_wire): every token-row buffer (all-gathered rows, contrib,
arrivals) is u32 [rows * 5, 128] with no per-row padding, so a run of rows is one DMA chunk
(the [rows, 20, 128] fp8 layout pads each row to its own 4 KiB tile and the DMA engine moves
it as a separate chunk; the remote push was bound by that). The kernel byte-transposes rows
to and from native fp8 tiles in VMEM, and gathers a tile's rows by straight-line DMAs from a
full SMEM token table inside the compute block. Bit-identical output.

Weight format: fp8 e4m3 with per-output-channel f32 scales (the baseline requantizes the
block-128 checkpoint this way at load); activations, intermediates and the EP wire are
per-row dynamic fp8.

q38jax load balancing (layer.balanced_slots), opt-in with Q38JAX_MOE_REPLICAS=2: with
layout.mirror_experts weights, each group of R devices (a chip's 2 TensorCores at R=2) holds the group's R * 64 experts. The group's
rows are cut into R equal
contiguous ranges (at most R - 1 experts split by row); range j's pairs are renamed to slot ids of
device g*R + j and the unchanged plan / expert / combine kernels run on R * 512 slots.
