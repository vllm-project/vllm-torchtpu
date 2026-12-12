# Adaptive Fused EP MoE (Qwen3.8 copy)

Qwen3.8-Flash's own copy of the adaptive fused expert-parallel MoE kernel and
serving layer; owned by `models/qwen4_exp` from this copy on.

- `kernel.py`: copied from
  `src/vllm_torchtpu/kernels/experimental/adaptive_fused_moe/kernel.py` at
  main bc45134a59ede523dd32e7edf02a35f3a188fca8, plus the Qwen3.8 changes
  listed in its provenance header. It still imports the shared `host.py`
  (layout constants and VMEM accounting) and `megablox.gmm_v2.swigluoai`
  unchanged. Pallas call names are the shared kernel's, so the programs this
  folder builds with every option off are the ones the shared kernel builds.
- `layer.py`, `vllm_adapter.py`: the model-owned serving layer and adapter
  (see their provenance headers). `layer.py` builds with `kernel.py` here.

## Prefill tail-tile rungs (`prefill_rungs`)

`tile_height_rungs` emits the short tile heights only on decode-sized builds,
where a routed expert is expected to fit in one tile and every tile is a tail.
On a prefill-sized build an expert spans several tiles and only its last tile
is short, so the bound skips the rungs there: each rung is one more copy of
the FFN body in the program text, paid by every tile. The `prefill_rungs=True`
build argument drops that bound. It defaults to off in the kernel; `layer.py`
passes the plan feature `MOE_ADAPTIVE_PREFILL_RUNGS`, which the served 16, 32
and 48 client profiles turn on (`variants.py`).

Prefill A/B, Qwen3.8-Flash served agentx point c32 (TP8 on v7x 2x2x1, MTP
K=3, AgentX trace, 3600 s, cold compile cache, recompilation check on), one
image, arms differ only in `prefill_rungs`:

| Metric | `prefill_rungs=True` | default | True vs default |
|---|---|---|---|
| p90 TTFT | 658 ms | 710 ms | -7.3% |
| p90 E2EL | 35,079 ms | 35,420 ms | -1.0% |
| Output TPS | 1,021.7 tok/s | 1,020.8 tok/s | +0.1% |
| programs after warm-up (rank 0) | 2355 | 2355 | +0 |

The program count is the same (the rungs are inside the same Pallas program);
p90 E2EL and TPS are inside run-to-run spread.
