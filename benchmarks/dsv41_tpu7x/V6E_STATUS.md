# DeepSeek-V4.1-Flash decode on TPU v6e: status and performance work

Status as of 2026-12-02. All numbers are decode-only, greedy, DSpark K=5, on **32 v6e chips** (eight
`ct6e-standard-4t` hosts forming one 4x8 block of a 16x16 slice), one engine at DP32/TP1/EP32.
Throughput is labelled engine total / per chip / per user.

> [!IMPORTANT]
> v6e decode is correct and about five times faster than the first working run, but it is still far
> from tpu7x per chip (408 vs 5,430 tok/s). There is no v6e recipe yet: prefill-to-decode has not been
> run end to end on v6e.

## Where it stands

| Load | Engine total (32 chips) | Per chip | Per user | Step time |
|---|---|---|---|---|
| 8 seqs/rank (256 concurrent) | 6,722 tok/s | 210 tok/s | 26.3 tok/s | 114 ms |
| 16 seqs/rank (512 concurrent) | 10,958 tok/s | 342 tok/s | 21.4 tok/s | 144 ms |
| 32 seqs/rank (1,024 concurrent) | 13,064 tok/s | 408 tok/s | 12.8 tok/s | 231 ms |
| 64 seqs/rank (2,048 concurrent) | not measured (no steady-state window) | | | |

Conditions: 1,000-token context, 768–2,048 output tokens, warm prefix cache, 384 batched tokens and
64 sequences per rank, compiled sizes 16/96/192/384.

Reference, tpu7x (4 chips, DP8/TP1/EP8): 21,715 tok/s, 5,430 per chip, 42.4 per user, 73 ms step.

First working v6e run, for comparison: 2,657 tok/s at 8 seqs/rank (252 ms step), nothing measurable above
that. That run used a 2,000-token context, so the comparison is not exactly like for like.

Correctness: the 50-states check returns 50 of 50 states in 1,205 characters, identical across every run
since the top-k fix. It has not been compared token for token against tpu7x.

## Why the tpu7x shape does not carry over

| | tpu7x | v6e |
|---|---|---|
| Memory per rank | about 95 GiB per core | 31.2 GiB per chip |
| Decode ranks needed for the weights | 8 (one host) | 32 (eight hosts) |
| Weights + programs per rank | 45.4 GiB | 20.6 GiB, leaving 8.2 GiB for KV cache |
| Native 4-bit float (MXFP4) weights in kernels | yes | no |
| SparseCore vector width / tile memory | 16 lanes / 512 KB | 8 lanes / 256 KB |

## Changes needed for v6e

All on branch `cpk/dsv41-v6e`. tpu7x defaults are unchanged, but the
tpu7x recipe has not been re-run with these changes.

| Change | Why |
|---|---|
| 4-bit expert weights decoded in the MoE kernel with 16-bit integer ops | v6e kernels reject native FP4. Bit-exact; 1.7–3x faster per MoE layer than the first (float) decode |
| SparseCore lane width configurable, 8 on v6e, including chunk counts | The first version left one chunk count at 16 lanes, so top-k scanned half of each row and output was wrong |
| SparseCore top-k kernels single-buffer when two copies do not fit tile memory | v6e tile memory is half of tpu7x |
| Prefill shape DP8/TP1/EP8 on one 2x4 host | KV transfer only accepts prefill engines with TP of 1 or 2 |
| Multi-host decode launcher: v6e settings, checkpoint freed from host RAM after load | v6e hosts have about 665–708 GiB RAM; the checkpoint takes 476 GiB of it |

## What the profiles showed

1. **First run:** the fused MoE kernel was about 270 ms of a 290 ms step. Everything else together was
   about 20 ms, in line with tpu7x. The cross-host path was ruled out (near-zero NIC traffic under load).
2. **After the decode fix:** one MoE layer on a single 8-chip v6e host takes 1.6–2.0 ms and is flat from 8
   to 384 tokens per rank.
3. **In the 32-rank engine at the 384-token size:** the same kernel takes about 4.2 ms per layer, roughly
   180 ms of a 275 ms profiled step. The single-host harness does not reproduce that extra cost.

The fit for the full engine is about 75 ms + 0.81 ms per token per rank. The fixed part matches the
single-host kernel timing; the per-token part does not.

## Open questions

- **The per-token cost in the 32-rank engine.** Two candidates, neither confirmed: activation traffic for
  expert parallelism across 32 chips (about 92 KB per token per layer), and work proportional to the
  kernel's worst-case receive buffer, which is sized for every token from every rank (74,240 rows at this
  size, four times the 8-rank case).
- **Tiny requests on an idle engine take about 25 s each.** Not investigated.
- **64 seqs/rank** needs a longer run to measure.
- **Prefill on v6e** runs and returns KV-transfer parameters, at a 2,048-token chunk; throughput is only
  roughly measured (about 11.5K tok/s per 8-chip host, with prefix-cache hits inflating it).

## Options from here

| Option | What it is | Expected effect | Cost |
|---|---|---|---|
| A | Find and fix the per-token cost in the 32-rank MoE path | Could bring 32 seqs/rank from 231 ms towards about 100 ms per step | Kernel work; about an hour of 32 chips per experiment |
| B | Store expert weights at 8 bits, no in-kernel decode, on 64 chips | Removes most of the remaining fixed MoE cost | Doubles the chips; untested |
| C | Stop here and document v6e as functional but slow | None | None |

Even with A fully successful, v6e would likely land well below tpu7x per chip: each v6e rank still has to
pass all of its experts' weights through a decode on every step, which tpu7x does not.

## Evidence

In `results/v6e/` next to this file:

- `mh3_first_correct/`; `mh4_profile_f32_decode/` first profile and step-time fit; `mh5_i16_decode_mnbt384/` run with the new decode and
  larger batches; `mh6_profile_32seqs/` profile at 32 seqs/rank.
- `single_host/moe_time2.out`, `moe_time3.out`: single-host timing of the real MoE kernel.
- `tools/test_sc_topk.py`: exactness test for the SparseCore top-k kernels at 8 lanes.
