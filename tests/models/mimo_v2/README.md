# MiMo-V2 tests (`tests/models/mimo_v2`)

CPU unit tests for `src/vllm_torchtpu/models/mimo_v2/`: registration, the
per-layer attention geometry, the fused fp8 qkv_proj dequantization against a
float64 reference built from the checkpoint's chunk layout, the MXFP4 expert
decode and its fp8 `store_dtype: mxfp4` patch, V padding and attention sinks,
the attention layers' route to the model's RPA v3 copy, and which checkpoint
tensors are skipped. `test_mimo_v2_rpa_block_sizes.py` checks that copy's
window-capped KV blocks on CPU; `test_mimo_v2_rpa_sinks.py` runs its sink and
sliding-window kernel against the reference and needs a TPU.
