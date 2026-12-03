#!/usr/bin/env bash
# Tile-height experiment: every run on the one 8-chip v6e pod, in sequence.
S=/usr/local/google/home/chaitanyapk/.gemini/jetski/brain/386b2d65-9703-489e-bab9-9f2f69e34bbc/scratch/v6e
cd $S
bash v6e8_run.sh tiles_main 'VLLM_TPU_MOE_MAX_CAPACITY=512 MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE=1 python3 /tmp/time_moe_tiles.py' $S/time_moe_tiles.py
bash v6e8_run.sh tiles_default 'MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE=1 CAPS=128,256 python3 /tmp/time_moe_tiles.py' $S/time_moe_tiles.py
bash v6e8_run.sh tiles_rungs2 'VLLM_TPU_MOE_MAX_CAPACITY=512 MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE=2 python3 /tmp/time_moe_tiles.py' $S/time_moe_tiles.py
bash v6e8_run.sh tiles_fp4_tests 'python3 -m pytest -q -p no:cacheprovider tests/kernels/fused_moe/test_fused_ep_moe_v2.py -k fp4 2>&1 | tail -40'
