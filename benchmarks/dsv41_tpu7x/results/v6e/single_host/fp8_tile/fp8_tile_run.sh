#!/usr/bin/env bash
# In the pod, from /workspace/vllm-torchtpu (overlay applied): tests, plain-jax exactness/tune, engine-path dump/compare/time.
cd /workspace/vllm-torchtpu
source /tmp/sh_env.sh
export PYTHONPATH=/workspace/vllm:/workspace/vllm-torchtpu/src
E=VLLM_TPU_FP8_LINEAR_PALLAS_DOT
R="bash /tmp/run_moe_torch.sh python3 /tmp/fp8_tile_check.py"
STAGE=${1:-all}
if [ "$STAGE" = all ] || [ "$STAGE" = tests ]; then
  echo "#### gate tests (host, JAX_PLATFORMS=cpu)"; JAX_PLATFORMS=cpu python3 -m pytest -q -p no:cacheprovider tests/kernels/test_fp8_dot_gate.py 2>&1 | tail -15
fi
if [ "$STAGE" = all ] || [ "$STAGE" = jax ]; then
  echo "#### plain jax: exactness + time vs XLA (excess precision off, as torch_tpu)"
  XLA_FLAGS=--xla_allow_excess_precision=false python3 /tmp/fp8_tile_jax.py all 2>&1 | grep -E "^(jax|EXACT|TIME|  |Traceback|.*Error)"
fi
if [ "$STAGE" = all ] || [ "$STAGE" = tune ]; then
  echo "#### plain jax: block_n sweep"
  python3 /tmp/fp8_tile_jax.py tune 2>&1 | grep -E "^(TIME|  |Traceback|.*Error)"
fi
if [ "$STAGE" = all ] || [ "$STAGE" = engine ]; then
  export FP8_TILE=1
  echo "#### engine dump off"; env $E=0 $R --dump /tmp/tile_off.npz 2>&1 | grep -E "^(DUMP|VLLM_TPU_FP8|Traceback|.*Error)"
  echo "#### engine dump on"; $R --dump /tmp/tile_on.npz 2>&1 | grep -E "^(DUMP|VLLM_TPU_FP8|Traceback|.*Error)"
  echo "#### engine compare off vs on"; python3 /tmp/fp8_tile_check.py --compare /tmp/tile_off.npz /tmp/tile_on.npz
  echo "#### engine time on"; $R --time --nw 8 --lens 16,48 2>&1 | grep -E "^(TIME|VLLM_TPU_FP8|Traceback|.*Error)"
  echo "#### engine time off"; env $E=0 $R --time --nw 8 --lens 16,48 2>&1 | grep -E "^(TIME|VLLM_TPU_FP8|Traceback|.*Error)"
fi
if [ "$STAGE" = all ] || [ "$STAGE" = regress ]; then
  echo "#### w8a16 tests"; python3 -m pytest -q -p no:cacheprovider tests/layers/adapter/quantization/test_fp8_w8a16.py 2>&1 | tail -4
fi
echo "#### END"
