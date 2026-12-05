#!/usr/bin/env bash
# Free the 510 GB checkpoint from host tmpfs once this host's 4 TPU ranks have loaded their weights.
# Mandatory on ~700 GiB RAM TPU v6e hosts to avoid node-memory eviction at high concurrency.
set -uo pipefail
while sleep 10; do
  if [ "$(grep -c 'Memory statistics |' /dev/shm/mh_decode.log 2>/dev/null || echo 0)" -ge 4 ]; then
    rm -f /dev/shm/DeepSeek-V4.1-Flash/*.safetensors /dev/shm/DeepSeek-V4.1-Flash/.done_*
    echo deleted > /dev/shm/ckpt_deleted
    exit 0
  fi
done
