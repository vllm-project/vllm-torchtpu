# DeepSeek-V4.1-Flash decode on TPU v6e: status and performance work

Status as of 2026-12-02 (evening update: tile-height ladder off, options 1 and 2 tried). All numbers are decode-only, greedy, DSpark K=5, on **32 v6e chips** (eight
`ct6e-standard-4t` hosts forming one 4x8 block of a 16x16 slice), one engine at DP32/TP1/EP32.
Throughput is labelled engine total / per chip / per user.

> [!IMPORTANT]
> v6e decode is correct and about six times faster than the first working run, but it is still far
> from tpu7x per chip (500 vs 5,430 tok/s). There is no v6e recipe yet: prefill-to-decode has not been
> run end to end on v6e.

## Where it stands

| Load | Engine total (32 chips) | Per chip | Per user | Step time |
|---|---|---|---|---|
| 8 seqs/rank (256 concurrent) | 8,495 tok/s | 265 tok/s | 33.2 tok/s | 90 ms |
| 16 seqs/rank (512 concurrent) | 12,415 tok/s | 388 tok/s | 24.2 tok/s | 123 ms |
| 32 seqs/rank (1,024 concurrent) | 15,996 tok/s | 500 tok/s | 15.6 tok/s | 189 ms |
| 64 seqs/rank (2,048 concurrent) | not measured (no steady-state window; per-token latency 82.8 ms per user) | | | |

Conditions: 1,000-token context, 768 output tokens, warm prefix cache, 384 batched tokens and 64 sequences
per rank, compiled sizes 16/48/96/192/256/384, tile-height ladder off. Fit: about 57 ms + 0.69 ms per token
per rank.

Earlier the same day, with the ladder on and four compiled sizes: 6,722 / 10,958 / 13,064 tok/s at 8 / 16 /
32 seqs/rank.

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
| Fused MoE kernel emitted at one tile height on v6e (`MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE=1`, set by the launcher) | On v6e a tile costs its pass over the expert's weights, not its rows; the short-tile ladder only adds overhead (1.10 vs 1.68 ms per layer at 48 tokens/rank) |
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

## Options 1 and 2, tried

**Option 1, the MoE path at 32 ranks.** Timed in the real kernel on one 8-chip v6e host, then in the 32-chip
engine.

| Tried | Result |
|---|---|
| Receive buffer forced to the 32-rank worst-case size | No effect on kernel time; ruled out |
| Receive slab kept in main memory (`VLLM_TPU_MOE_PUSH_FROM_VMEM=0`) | No effect |
| Batched transfers to other ranks (coalesced push) | No effect on one host |
| Tile-height ladder off | 1.10 vs 1.68 ms per layer at 48 tokens/rank, 1.30 vs 1.90 at 192; +20–25% throughput in the 32-chip engine. Adopted |
| 256-row tiles | Inconclusive: the test was invalid. It lifted the 128-row clamp in `layer.py` but not the second one in `kernel.py`, so the routing tables and the kernel were built for different tile sizes, and the chip halted. Needs a consistent retry |

Profile at 32 seqs/rank after these changes (192-token program, 14 steps): about 153 ms of device time per
step, of which the MoE kernel is about 93 ms (2.16 ms per layer; the same kernel takes 1.30 ms on one host
with uniform routing), other matmuls about 24 ms, draft sampling about 8 ms, attention about 12 ms. The step
measured without profiling is 189 ms.

The most likely reason the kernel is slower in the engine than on one host: a tile holds at most 128 rows, and
each extra tile for an expert is another pass over that expert's weights. At 32 seqs/rank an expert averages
96 rows, so real (skewed) routing pushes many experts into a second tile. This has not been confirmed
directly.

**Option 2, 8-bit expert weights on 64 chips.** Not built. Timed with the kernel's existing 8-bit-weight path
on one 8-chip host at DSv4.1 sizes: 0.73–1.17 ms per layer at 6 experts per rank (what 64 ranks would hold),
against 1.10–1.91 ms today with 4-bit weights at 12 per rank. That is at most about a 2x gain on the MoE
layer for twice the chips, so per-chip throughput would most likely fall.

## Open questions

- **Tile limit of 128 rows.** Lifting it is the change most likely to help large batches on v6e. It has not
  had a valid test yet (see the table above).
- **64 seqs/rank** has no measured throughput yet.
- **Tiny requests on an idle engine take about 25 s each.** Not investigated.
- **Host-side time.** About 35 ms of the 189 ms step at 32 seqs/rank is outside device execution.
- **Prefill on v6e** runs and returns KV-transfer parameters, at a 2,048-token chunk; throughput is only
  roughly measured. Prefill-to-decode has not been run end to end.

## Options from here

| Option | What it is | Expected effect | Cost |
|---|---|---|---|
| A | Retest tiles above 128 rows with every clamp lifted consistently | Fewer weight passes at 32+ seqs/rank; size of gain unknown | Kernel debugging on one 8-chip host, then an hour of 32 chips |
| B | Run prefill-to-decode gates on v6e and write a v6e recipe at today's performance | A reproducible v6e recipe | One 8-chip host plus 32 chips for about two hours |
| C | Stop here | None | None |

Even with A, v6e would likely stay well below tpu7x per chip: every v6e rank has to decode and pass all of
its experts' weights on every step, about 60 ms of fixed cost that tpu7x does not pay.

## Evidence

In `results/v6e/` next to this file:

- `mh3_first_correct/`; `mh4_profile_f32_decode/` first profile and step-time fit; `mh5_i16_decode_mnbt384/` run with the new decode and
  larger batches; `mh6_profile_32seqs/` profile at 32 seqs/rank; `mh7_ladder_off/` the current numbers and
  profile.
- `single_host/`: timing of the real MoE kernel on one 8-chip host (decode variants, receive buffer, push
  variants, tile-height ladder, 8-bit weights, 256-row tiles).
- `tools/test_sc_topk.py`: exactness test for the SparseCore top-k kernels at 8 lanes.
