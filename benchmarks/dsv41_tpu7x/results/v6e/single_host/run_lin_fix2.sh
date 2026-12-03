#!/usr/bin/env bash
# Final code: kernel-on dump vs the kernel-off dump already in /tmp, timing with the default setting, unit tests.
E=VLLM_TPU_FP8_LINEAR_PALLAS_DOT
R="bash /tmp/run_moe_torch.sh python3 /tmp/lin_fix_check.py"
while pgrep -f bootstrap_nockpt >/dev/null; do sleep 5; done  # a reused node can carry a stale SETUP_DONE
python3 -c "import torch, torch_tpu" 2>/dev/null || { echo "runtime not installed"; exit 9; }
export LINFIX_SUBSET=1
echo "#### dump off (subset)"; env $E=0 $R --dump /tmp/fix_off.npz 2>&1 | grep -E "^(DUMP|VLLM_TPU_FP8|Traceback|.*Error)"
echo "#### dump on (default env)"; $R --dump /tmp/fix_on2.npz 2>&1 | grep -E "^(DUMP|VLLM_TPU_FP8|Traceback|.*Error)"
echo "#### compare off vs on"; python3 /tmp/lin_fix_check.py --compare /tmp/fix_off.npz /tmp/fix_on2.npz
echo "#### time on (default env)"; $R --time 2>&1 | grep -E "^(TIME|VLLM_TPU_FP8|Traceback|.*Error)"
echo "#### gate test"; python3 -m pytest -q -p no:cacheprovider tests/kernels/test_fp8_dot_gate.py 2>&1 | tail -4
echo "#### w8a16 tests"; python3 -m pytest -q -p no:cacheprovider tests/layers/adapter/quantization/test_fp8_w8a16.py 2>&1 | tail -4
echo "#### quantized_matmul kernel tests, fix on"; python3 -m pytest -q -p no:cacheprovider tests/kernels/test_quantized_matmul_kernel.py 2>&1 | tail -3
echo "#### quantized_matmul kernel tests, fix off"; env $E=0 python3 -m pytest -q -p no:cacheprovider tests/kernels/test_quantized_matmul_kernel.py 2>&1 | tail -3
python3 -m pytest -q -p no:cacheprovider tests/kernels/test_quantized_matmul_kernel.py 2>&1 | grep -m3 "^E " 
