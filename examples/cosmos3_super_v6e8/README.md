# Cosmos3-Super on TPU v6e-8

Serving recipes for `nvidia/Cosmos3-Super` on one TPU v6e-8 (2x4) slice:
INT8 weights, FP8 KV cache, TP=2 x DP=4.

## Result

| Workload | Concurrency | Throughput per chip | Node throughput (8 chips) |
|---|---:|---:|---:|
| Stills (1024px, ~2.4k prompt tokens) | 768 | **7.47 stills/s** | 59.72 stills/s |
| Clips (16 frames, 1080p, ~11.6k prompt tokens) | 54 (300 s) / 64 (120 s) | **0.53 / 0.55 clips/s** | 4.23 / 4.42 clips/s |

**How it was measured:**

- Stills: 60 s ramp, then 300 s steady (0% multimodal cache hit rate, 0 failed
  requests, 0 KV preemptions, 99.75% valid JSON, 0.415 s median / 0.638 s p99 TTFT).
- Clips: 300 s steady at concurrency 54 (`0.53 clips/s/chip`, 99.76% valid JSON)
  and 120 s steady peak at concurrency 64 (`0.55 clips/s/chip`, 100.0% valid JSON).

## What was added on top of the v6e-4 recipe

### Prefill & attention kernels

- `TPU_V6E_QKV_FP8KV=1` uses a fused INT8 QKV + QK-Norm + NeoX M-RoPE Pallas
  kernel that outputs pre-packed `float8_e4m3fn` KV directly into batched RPA
  (`forward_fp8kv`), removing standalone FP8 KV clamp/convert/pack fusions on
  SP prefill buckets (bit-exact `0.00e+00`).
- `TPU_V6E_RPAM_Q128_K512=1` selects `BlockSizes(bq_sz=128, bq_c_sz=128, bkv_sz=512, batch_size=2)`
  for mixed prefill on v6e in `1024 <= total_q_tokens <= 6144`.
- Split-ring INT8 MLP is enabled down to `m_sp >= 768` (`M >= 1536`) with
  `gate_up` `bm` tile sizes up to `768` (`768, 640, 512, 384, 256, 128`).

### High-concurrency stills host & structured decoding

- Overlapped `EngineCore.step()` drains deferred suffix-trie updates and
  incoming `ADD` requests while the TPU executes the step.
- `BatchGrammarMatcher` uses `max_threads=20` and `batch_threshold=8` with
  `batch_rollback`, and `OnlineSuffixTrie.record_completed()` throttles steady-state
  updates to 1-in-16 after filling the ring buffer.
- Raised `_PALLAS_W8A16_MAX_M = 768` in `sharded_greedy.py` so the fused Pallas
  W8A16 vocab-sharded structured greedy kernel covers `m=512/640/768` decode buckets.
- Stills recipe uses `MAX_NUM_SEQS=192` per DP replica (`compile_sizes=[768, 1536, 3072, 4608]`,
  `num_speculative_tokens=3`, `TPU_XGRAMMAR_ADAPTIVE_K=0`, `TPU_SP_INT8_MIN_TOKENS=1536`,
  `--gpu-memory-utilization 0.86`, `VLLM_MQ_MAX_CHUNK_BYTES_MB=128`).

## Run

```bash
# Stills (7.47 stills/s/chip on v6e-8):
bash examples/cosmos3_super_v6e8/serve_stills.sh /path/to/Cosmos3-Super

# Video clips (0.55 clips/s/chip peak / 0.53 300s steady on v6e-8):
bash examples/cosmos3_super_v6e8/serve_clips.sh /path/to/Cosmos3-Super
```

## Notes

- Verify `VLLM_TPU_DEVICE_ORDER` pairs each TP=2 group onto 1-hop ICI neighbours
  for your v6e-8 host (default `"1,3,2,0,4,7,5,6"` matches standard v6e-8 VFIO order).
- See `examples/cosmos3_super_v6e4/README.md` for baseline architecture details
  and the clips `ego_motion` INT8 parity note.
