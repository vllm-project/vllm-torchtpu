#!/usr/bin/env bash
cd /workspace/vllm-torchtpu
source /tmp/sh_env.sh
export PYTHONPATH=/workspace/vllm:/workspace/vllm-torchtpu/src
E=VLLM_TPU_FP8_LINEAR_PALLAS_DOT
R="bash /tmp/run_moe_torch.sh python3 /tmp/fp8_tile_check.py"
echo "#### epilogue (plain jax, excess precision off)"; XLA_FLAGS=--xla_allow_excess_precision=false python3 /tmp/fp8_tile_epi.py 2>&1 | grep -E "^(EPI|Traceback|.*Error)"
export FP8_TILE=1
echo "#### engine time on"; $R --time --nw 8 --lens 16,48 2>&1 | grep -E "^(TIME|VLLM_TPU_FP8|Traceback|.*Error)"
echo "#### engine time off"; env $E=0 $R --time --nw 8 --lens 16,48 2>&1 | grep -E "^(TIME|VLLM_TPU_FP8|Traceback|.*Error)"
echo "#### w8a16 tests"; python3 -m pytest -q -p no:cacheprovider tests/layers/adapter/quantization/test_fp8_w8a16.py 2>&1 | tail -3
echo "#### END"
