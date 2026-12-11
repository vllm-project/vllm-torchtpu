# MiMo-V2 tests (`tests/models/mimo_v2`)

CPU unit tests for `src/vllm_torchtpu/models/mimo_v2/`: registration, the
per-layer attention geometry, the fused fp8 qkv_proj dequantization against a
float64 reference built from the checkpoint's chunk layout, the MXFP4 expert
decode, V padding and attention sinks, and which checkpoint tensors are skipped.
The RPA v3 sink kernel itself needs a TPU.
