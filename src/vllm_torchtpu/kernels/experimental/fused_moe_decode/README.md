# Fused MoE Decode Kernel

One Pallas call per rank that runs a MoE block's routed experts, its shared
expert and the cross-rank all-reduce, for small token counts. Opt-in with
`FUSED_MOE_DECODE_KERNEL=1`.

## API

```python
from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    fused_moe_decode,
    vmem_bytes,
)

out = fused_moe_decode(
    rank,                 # int32[1], this rank's mesh index
    hidden,               # [T, H] bf16, the same on every rank
    w1, w2,               # [E, H, 2i] / [E, i, H], this rank's experts
    w1_scale, w2_scale,   # [E, 1, 1, 2i] / [E, 1, 1, H] f32 per channel
    shared_w1, shared_w1_scale,  # [H, 2i_s] / [1, 2i_s]
    shared_w2, shared_w2_scale,  # [i_s, H] / [1, H]
    shared_gate_weight,   # [H, 1], output scaled by sigmoid(hidden @ it);
                          # None for an ungated shared expert
    topk_weights, topk_ids,      # [T, k] from the caller's router
    n_ranks=8,
    expert_start=None,    # global id of the first local expert (EP); None for TP
    scatter_rows=False,   # True for DP attention, see below
    routed_scale=1.0,     # scales the routed experts only (GLM-5.2: 2.5)
    i_block=None,         # force blocked mode with this width (tests)
    swiglu_limit=None,    # L: SiLU(min(gate, L)) * clip(up, -L, L)
                          # (GLM-5.3: 10)
    replica_weights=None, # EP: (w1, w2, w1_scale, w2_scale) of R replica
                          # slots [R, ...], see "Replicated experts"
)  # -> [T, H] bf16, all-reduced, identical on every rank
   #    scatter_rows=True: [T / n_ranks, H], this rank's rows only
```

- Call it inside `shard_map` over the mesh, one call per rank.
- **TP experts:** every rank holds all experts with the intermediate dimension
  sliced (`i = I / n_ranks`).
- **EP experts:** each rank holds whole experts `[expert_start, expert_start + E)`.
  `topk_ids` stay global; routes owned by other ranks are skipped and summed in
  by the all-reduce.
- `scatter_rows=True` (DP attention): `hidden`, `topk_weights` and `topk_ids`
  are the global batch, all-gathered rank-major by the caller. The all-reduce
  becomes an all-to-all + local sum over token rows (reduce-scatter
  semantics). Rank `r` returns rows
  `[r·T/n, (r+1)·T/n)` and no all-gather runs. Needs `T % n_ranks == 0`.
- `routed_scale` multiplies the routed sum, never the shared expert, as vLLM's
  `MoERunner` applies `routed_scaling_factor`.
- `vmem_bytes(tokens, h, i, i_s, experts, n_ranks, weight_dtype)` returns the
  VMEM one call declares. The adapter uses it to refuse a token cap that cannot
  compile. `plan_weight_ring` returns the block width (None for whole
  experts) and ring depth one call uses.

### Routing in the kernel

`fused_moe_decode_routed` takes the router's scores `[T, n·E]` f32 (the
scoring function's output over every global expert) and the noaux correction
bias `[n·E]` f32 (None for none) in place of `topk_weights, topk_ids`, plus
`topk`, `renormalize` and `route_scale` (the routed layer's
`routed_scaling_factor`). EP experts, TP attention and an ungated shared
expert only, up to 256 rows (picked 128 rows at a time). The kernel picks
each token's top-k of `scores + bias` (ties to the lowest id, as `kernels/router_topk.py`), weighs
the picks by their scores as `moe_routing.select_experts` does, and builds
the route-weight table, the touched experts and the replica balance itself;
its small inputs are copied in at entry. The expert ids are XLA's; a route
weight can differ from XLA's in its last bit (the renormalization's sum
order), before the bf16 rounding both apply. The adapter arms it for decode
steps of layers whose op serves every step (`FUSED_MOE_DECODE_REPLICAS > 0`),
opt-out `FUSED_MOE_DECODE_ROUTE_IN_KERNEL=0`.

On a 16-row step whose routed rows (the rows up to the last one with a route)
fit in 1, 2, 4 or 8, the kernel all-reduces only those rows' partials, in one
hop; the rows past them (padding rows, which route nowhere) come back 0
instead of the shared expert's output.

Up to 64 padded rows (the dense loop) the replica balance may split a
replicated expert's intermediate blocks between its two holders (the holder
takes the last ones), so that expert's sum runs on two ranks: its output can
differ in the last bits from a whole-expert balance.

### Serving

`layers/adapter/fused_moe_decode.py` arms eligible layers once after load. That
includes the MTP drafter. An armed layer runs this kernel for steps of up to
`FUSED_MOE_DECODE_KERNEL_MAX_TOKENS` tokens (default 256). On the target
model's EP layers larger steps go back to the MoE runner, which runs them
exactly as with the kernel off (the backbone warmup traces each side of the
token-count branch). In the drafter, which compiles one trace, and on
TP-expert layers, larger steps run the regular GMM MoE, the shared expert and
one all-reduce inside the same exported program.

Two shared-expert conventions are served: Qwen3.5's gated shared expert, and
GLM-5.2's ungated `DeepseekV2MLP` with `routed_scaling_factor` 2.5. The op
applies the factor to the routed experts only; where the op serves every step,
arming sets the runner's factor to 1.0.
GLM-5.3 adds a clamped SwiGLU to GLM-5.2's convention, in the routed experts
(the GMM path's `silu_and_mul_with_clamp`) and in the shared expert, which
declares the same `swiglu_limit`; the op applies it to both.
Every EP rank must arm the same layers, so arming compares across ranks and
raises at load on any mismatch.

## When to use it

Use it when all of these hold:

- Decode or other small batches: up to a few hundred tokens per step. Above
  that, prefill-style kernels win.
- Attention is TP (every rank sees every token, output all-reduced), or DP with
  `scatter_rows=True` (see below).
- The MoE is TP-sharded, or EP with `ep_size == mesh size`.
- Weights are FP8 with per-channel scales, the activation is SiLU or SiLU with
  the GMM path's clamp (`silu_and_mul_with_clamp`), and there are no expert
  biases.
- The shared expert has a sigmoid gate (Qwen3.5), is an ungated
  `DeepseekV2MLP` (GLM-5.2), or, with the clamped activation, GLM-5.3's
  `Glm5NextMLP` clamping at the same `swiglu_limit`. The activation dtype is
  not FP16 when `routed_scaling_factor` is not 1, and there are no routed
  input/output transforms.
- `i`, `i_s` and `H / n_ranks` are multiples of 128, and `i_s <= i`.
- Experts of any size. Those whose 3 whole-expert slots do not fit VMEM
  (GLM-5.2 EP16) stream in blocks; see Design.

Do not use it for prefill-sized steps.

The adapter declines a layer that fails these checks, and that layer keeps the
GMM path.

### DP attention

With DP attention each rank owns T/n tokens. The caller all-gathers every
rank's tokens and routing, rank-major, and calls the kernel with
`scatter_rows=True`. The kernel computes the experts over the global batch and
ends with an all-to-all + local sum over token rows, so each rank gets back
exactly its own T/n rows. The kernel runs no all-gather. Things to know:

- The token cap counts global tokens: a cap of 256 at DP8 is 32 tokens per
  rank. Larger DP decode batches are better served by fused EP MoE, which
  works on each rank's own rows.
- The start all-gather runs in XLA, outside the kernel, and is not hidden.
- Small per-rank row counts (T/n not a multiple of 16) use an FP32 wire.

The serving adapter does not support DP attention yet; that is TBD. Today it
arms only with TP attention (DP 1).

## Design

- **No dispatch.** Each active expert runs on all `T` tokens in their original
  order. The route weight zeroes the rows the expert does not own. At decode
  sizes this is cheaper than sorting, permuting and combining. Nothing
  intermediate goes to HBM.
- **Compact rows.** From 128 padded tokens, when its buffers leave the weight
  ring unchanged, each active expert runs on its routed rows only: a per-slot
  table of routed tokens is built in the kernel, and each expert's hidden
  states, route weights and accumulator rows are gathered into 32-row tiles
  before its first unit and written back after its last. Each accumulator row
  gets the same additions in the same order, so the output is bit-identical
  to the all-rows loop. The kernel name ends in `-compact_32`.
- **Active-expert compaction.** XLA builds a dense `[T, E]` route-weight table
  and an active mask. The kernel compacts the active expert ids into SMEM and
  visits only those.
- **Weight ring.** Each active expert's `w1/w2` slices stream from HBM through
  a ring of VMEM slots. Ring depth is between 3 and 6, picked by VMEM size. The
  ring is primed while the shared expert computes. Expert `j+1`'s first matmul
  is issued during expert `j`'s elementwise chain, so the MXU stays busy while
  the VPU quantizes.
- **Blocked mode.** When 3 whole-expert slots do not fit VMEM, each active
  expert streams as `i / ib` units: a gate block with its matching up block of
  `w13`, and the matching rows of `w2`. `ib` is 256 (else 128) and the ring is
  up to 6 units deep. Each block's down-projection partial adds into the same
  accumulator. The choice depends on expert size only, so Qwen3.5 and GLM-5.2
  TP keep whole experts and the unchanged program. The kernel name ends in
  `-ib_<ib>`.
- **Numerics.** Hidden states and the activated intermediate are quantized to
  FP8 with one scale per row per 512 columns, the block `gmm_v2` uses with the
  kernel off (in blocked mode the intermediate per row per block). Each block's
  partial product is scaled and summed in FP32, into one VMEM accumulator.
  The hidden size must be a multiple of 512.
- **Shared expert in-kernel.** Its slice is loaded once at entry and computed
  first, gated by `sigmoid(x · w_g)` or ungated.
- **In-kernel all-reduce.** A direct all-to-all with a local sum over column
  chunks, then an all-gather, with bf16 on the wire: each rank sends every
  peer the chunk that peer keeps in one remote copy, and sums the n chunks it
  receives. That gives reduce-scatter semantics without a ring or per-hop
  reduction, one hop of n concurrent copies instead of n - 1 dependent steps,
  which suits latency-bound decode sizes. With `scatter_rows` it is the
  all-to-all + local sum over token rows only. The cross-rank barrier is
  signalled at entry and waited only before the all-to-all, so the expert
  loop hides it.
- **Limits.** All tokens, the accumulator and the all-to-all buffers stay
  resident in VMEM. That caps the token count, and `vmem_bytes` computes the
  cap.

## Replicated experts

Under EP the all-reduce at the end of each call waits for the rank that
streams the most touched experts. `FUSED_MOE_DECODE_REPLICAS=N` gives each
rank N replica slots: local expert `j < N` of block `b` is also held by block
`replica_holder_block(b, j, n)`, and the adapter sends those weights point to
point once at arming. Each call, the kernel's scalar core runs the same greedy
assignment on every rank and runs every touched replicated expert on one of
its two holders, evening out the experts each rank streams. Which rank's
partial sum carries an expert then varies with the routing, so the output
differs from the replica-free kernel by rounding (BF16 on the wire). The slots
are graph inputs the kernel-off path does not read, so a layer with replicas
keeps one op for every step (the GMM MoE inside the op above the cap), also
in the target model. Costs N experts of HBM per rank and MoE layer.
