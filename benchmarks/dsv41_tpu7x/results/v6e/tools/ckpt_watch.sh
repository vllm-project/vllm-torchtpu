#!/usr/bin/env bash
# Free the checkpoint's host RAM once this host's 4 ranks have loaded their weights.
while sleep 10; do
  if [ "$(grep -c 'Memory statistics |' /dev/shm/mh_decode.log 2>/dev/null)" -ge 4 ]; then
    rm -f /dev/shm/DeepSeek-V4.1-Flash/*.safetensors /dev/shm/DeepSeek-V4.1-Flash/.done_*
    echo deleted > /dev/shm/ckpt_deleted; exit 0
  fi
done
