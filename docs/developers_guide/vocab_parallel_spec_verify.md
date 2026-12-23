# Vocab-Parallel Speculative Verification (VPS)

This guide explains the design of vocab-parallel speculative verification in
`src/vllm_torchtpu/layers/adapter/sample/vp_sampler.py` and in-graph
counter-based uniform RNG in
`src/vllm_torchtpu/layers/adapter/sample/counter_uniform.py`.

## Motivation

During speculative decoding verification under tensor parallelism (`TP > 1`),
all-gathering full-vocabulary target logits `[N, V / TP] -> [N, V]` across TP
ranks incurs high ICI bandwidth and latency. Similarly, eager host-dispatched
`torch.rand` draws add separate XLA program launches and HBM round-trips.

## Algorithm Overview

### 1. Per-Shard Stable Candidate Preselection
Each TP rank extracts its shard's exact top-`kc` candidates plus a `(kc + 1)`-th
sentinel value per row via `distributed_sampling._extract_candidates(...,
return_sentinel=True, stable=True)`:

- Non-multiple shard widths are padded to whole blocks with `-inf`.
- For `bfloat16` within the key bit budget (`num_blocks <= 256` and
  `k * block_size <= 8192`), tie-free `int32` keys encode `(value desc,
  position asc)` so `torch.topk` matches a stable descending sort. `-0.0`
  (`0x8000`) is canonicalized to `+0.0` in integer space so OpenXLA's
  `AlgebraicSimplifier` cannot fold the canonicalization away.
- All other dtypes or shapes fall back to `torch.sort(..., descending=True,
  stable=True)`.

### 2. Single Packed Candidate All-Gather
Values, global token IDs, and sentinels are bit-packed into a single `int32`
payload `[N, 2 * kc + 1]` and all-gathered once across TP ranks, yielding
merged candidates `[N, TP * kc]` and per-rank sentinels `[N, TP]`.

### 3. Sentinel Completeness Test & Per-Row Full-Vocab Fallback
For active non-greedy rows:
- A row is **range-flagged** if `top_k` is outside `[1, kc]`.
- A row is **tie-flagged** if fewer than `top_k` merged candidates are strictly
  greater than the maximum sentinel across ranks (meaning a tie at the `top_k`
  boundary may have dropped valid tokens outside the top-`kc` per shard).

Up to `fallback_rows` flagged rows (prioritizing range-flagged rows, then
tie-flagged rows) gather full-vocabulary logits across TP and run exact
full-vocab bonus sampling and `_rejection_accept_and_recover`. Any flagged rows
beyond `fallback_rows` remain on candidate-only sampling and are counted in
`stats = [flagged_rows, covered_rows, uncovered_rows]`.

### 4. In-Graph Counter-Based Uniform RNG
When callers pass `draws=(counter, vocab, counter_uniform_at)`, `vp_verify_fb`
evaluates uniforms in-graph only at the merged candidate IDs (and any fallback
rows) using two keyed rounds of MurmurHash3's 32-bit finalizer (`fmix32`).
Because every TP rank holds the same `int32` counter, all ranks generate
identical uniforms without host-side RNG launches.

Element indices partition one verify step into three disjoint regions matching
eager draw order:

```text
bonus   (row r, token j): r * V + j                (r < B, j < V)
accept  (slot t)        : B * V + t                (t < T_a)
recover (row t, token j): B * V + T_a + t * V + j  (t < T, j < V)
```
