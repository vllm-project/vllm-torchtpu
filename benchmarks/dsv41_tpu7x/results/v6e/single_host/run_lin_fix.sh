#!/usr/bin/env bash
# In the pod, from /workspace/vllm-torchtpu: exactness (kernel off vs on), then timing (off, on).
E=VLLM_TPU_FP8_LINEAR_PALLAS_DOT
R="bash /tmp/run_moe_torch.sh python3 /tmp/lin_fix_check.py"
echo "#### dump off"; env $E=0 $R --dump /tmp/fix_off.npz 2>&1 | grep -E "^(DUMP|VLLM_TPU_FP8|Traceback|.*Error)" 
echo "#### dump on";  env $E=1 $R --dump /tmp/fix_on.npz 2>&1 | grep -E "^(DUMP|VLLM_TPU_FP8|Traceback|.*Error)"
echo "#### compare";  python3 /tmp/lin_fix_check.py --compare /tmp/fix_off.npz /tmp/fix_on.npz
echo "#### time off"; env $E=0 $R --time 2>&1 | grep -E "^(TIME|VLLM_TPU_FP8|Traceback|.*Error)"
echo "#### time on (default)";  $R --time 2>&1 | grep -E "^(TIME|VLLM_TPU_FP8|Traceback|.*Error)"
