# DeepSeek-V4.1-Flash Decode on TPU v6e (32 Chips): Public Reproduction Recipe

This recipe reproduces the optimized **32-chip TPU v6e (`DP32 / TP1 / EP32`)** decode results for `deepseek-ai/DeepSeek-V4.1-Flash` using **public sources only** — no private wheels, no private storage buckets, and no internal tooling.

| Input | Public Source | Version / Ref |
|---|---|---|
| `vllm-torchtpu` | `https://github.com/vllm-project/vllm-torchtpu` | branch `cpk/dsv41-v6e` |
| `vLLM` | `https://github.com/vllm-project/vllm` | tag `v0.33.0` + 4 patches in `../patches/vllm-v0.33.0/` |
| Container image | Docker Hub `vllm/vllm-tpu:nightly` | — |
| Runtime wheels | PyPI + `https://download.pytorch.org/whl/cpu` | `torch==2.13.0`, `torchvision==0.28.0`, `torch_tpu==0.2.0`, `libtpu==0.0.50`, `tpu-sync-torch==0.0.1.dev20261029081917`, `jax==0.11.2`, `jaxlib==0.11.2` |
| Checkpoint | Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash` (ungated) | 48 shards, ~510 GB |

---

## Which Mode to Pick

| Mode (`MODE=`) | Accuracy / Numerics | Key Settings | Best For |
|---|---|---|---|
| **`bitexact`** *(recommended default — no accuracy eval needed)* | **Bit-exact** end-to-end vs baseline (`50/50` US states, `1,205` chars, `sha256 3735fbc3e252`) | `cap=512`, `MNBT=768`, `SEQS=128`, tiled Pallas `fp8_dot`, `VLLM_TPU_MOE_FP4_B11=0` | Highest throughput without any format/rounding change (**25.4K** same / **28.9K** varied @ 32 seqs/rank; **51.0K** @ 64; **52.6K** @ 96) |
| **`lowlat`** *(bit-exact low-concurrency variant — no accuracy eval needed)* | **Bit-exact** (`sha256 3735fbc3e252`) | `cap=256`, `MNBT=384`, `SEQS=64`, tiled Pallas `fp8_dot`, `VLLM_TPU_MOE_FP4_B11=0` | Lowest per-user latency at 8 seqs/rank (**43.6+ tok/s/user**, `68.6 ms/step` vs `72.8 ms` at `cap=512`) |
| **`maxspeed`** *(opt-in — accuracy eval recommended before production default)* | Non-bit-exact (`e4m3b11fnuz` MoE format; equal per-layer FP32 error `rel_l2 0.0532` vs `0.0533`, passes `50/50` states, greedy text diverges) | `bitexact` + `VLLM_TPU_MOE_FP4_B11=1` (zero-copy v6e-native `e4m3b11fnuz` MoE widening) | Maximum measured speed across every batch size (**46.1 tok/s/user** @ 8; **29.1K** same / **31.9K** varied @ 32; **54.7K** @ 64; **55.1K** @ 96) |

---

## Prerequisites

- A GKE cluster with a free **TPU v6e `4x8` slice** (8 hosts × `ct6e-standard-4t`, 4 chips per host = 32 chips, ~700 GiB host RAM each) and `kubectl` access.
- Pods allowed `hostNetwork: true`, `privileged: true`, and a `hostPath` mount of `/dev/shm`.
- Outbound internet access from pods to GitHub, PyPI, `download.pytorch.org`, Docker Hub, and Hugging Face.

---

## Reproduction Steps

```bash
BRANCH=cpk/dsv41-v6e
RAW="https://raw.githubusercontent.com/vllm-project/vllm-torchtpu/${BRANCH}/benchmarks/dsv41_tpu7x"
K=/workspace/vllm-torchtpu/benchmarks/dsv41_tpu7x/public_v6e
MODE=bitexact   # bitexact (no accuracy eval needed) | lowlat | maxspeed (opt-in B11=1)

# 1. Create 8 pods (one per 4-chip v6e host), ~2 min
curl -fsSL "$RAW/public_v6e/pod_v6e.yaml" -o pod_v6e.yaml
for i in 0 1 2 3 4 5 6 7; do sed "s/INDEX/$i/g" pod_v6e.yaml | kubectl apply -f -; done
kubectl wait --for=condition=Ready pod -l role=v6e-decode --timeout=15m

# 2. Bootstrap all 8 pods in parallel from GitHub + PyPI + Hugging Face (~5-12 min)
for i in 0 1 2 3 4 5 6 7; do
  kubectl exec dsv41-v6e-d$i -- bash -c \
    "curl -fsSL '$RAW/public/bootstrap.sh' -o /tmp/bootstrap.sh && \
     (nohup setsid env VTT_REF='$BRANCH' bash /tmp/bootstrap.sh > /dev/shm/bootstrap.log 2>&1 < /dev/null &)" &
done; wait

#    Wait until all 8 pods print BOOTSTRAP_OK:
for i in 0 1 2 3 4 5 6 7; do echo -n "d$i: "; kubectl exec dsv41-v6e-d$i -- tail -n1 /dev/shm/bootstrap.log; done

# 3. Launch the 32-chip DP32/TP1/EP32 decode engine (~25-35 min compile to /health=200)
HEAD_IP=$(kubectl get pod dsv41-v6e-d0 -o jsonpath='{.status.podIP}')
for i in 0 1 2 3 4 5 6 7; do
  kubectl exec dsv41-v6e-d$i -- env HOST_INDEX=$i HEAD_IP=$HEAD_IP MODE=$MODE bash "$K/serve_v6e.sh"
  [ "$i" = 0 ] && sleep 5
done

#    Poll until head returns HTTP 200:
kubectl exec dsv41-v6e-d0 -- curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:9400/health

# 4. Sanity check on d0
kubectl exec dsv41-v6e-d0 -- python3 -u "$K/sanity.py"

# 5. Decode throughput sweep on d0 (8 / 16 / 32 seqs/rank, 768 out, ctx=1000, greedy, K=5)
#    Run twice; read repeat 2. (Note: x1_step_anatomy prints /chip divided by 16; divide engine tok/s by 32 for v6e.)
for rep in 1 2; do
  kubectl exec dsv41-v6e-d0 -- python3 -u \
    /workspace/vllm-torchtpu/benchmarks/dsv41_tpu7x/scripts/pd/x1_step_anatomy.py \
    --decode http://127.0.0.1:9400 --ctx 1000 --out-len 768 --concs 256,512,1024 --dp 32 --k 5 \
    --out /dev/shm/sweep_rep${rep}.json | grep '\[X1\]'
done
```

### Cleanup (release all 8 pods and host `/dev/shm`)

```bash
for i in 0 1 2 3 4 5 6 7; do
  kubectl exec dsv41-v6e-d$i -- bash -c 'pkill -9 -f "[v]llm serve" || true; pkill -9 -f "^VLLM::" || true; rm -rf /dev/shm/*' &
done; wait
kubectl delete pod -l role=v6e-decode
```

---

## Expected Performance (32× TPU v6e, DP32/TP1/EP32, DSpark `K=5`, `ctx=1000`)

| Load | `bitexact` (`MODE=bitexact`, no accuracy eval needed) | `maxspeed` (`MODE=maxspeed`, opt-in `B11=1`) |
|---|---|---|
| **8 seqs/rank (256 conc, 768 out)** | 10,592 tok/s (331/chip, 41.4/user, 72.8 ms) *(or `lowlat`: 11,165 / 43.6/user / 68.6 ms)* | **11,803 tok/s** (369/chip, **46.1/user**, **64.7 ms**) |
| **16 seqs/rank (512 conc, 768 out)** | 17,354 tok/s (542/chip, 33.9/user, 88.3 ms) | **19,319 tok/s** (604/chip, **37.7/user**, **79.4 ms**) |
| **32 seqs/rank (1,024 conc, 768 out)** | 25,417 tok/s (794/chip, 24.8/user, 121.0 ms) | **29,129 tok/s** (910/chip, **28.4/user**, **108.4 ms**) |
| **32 seqs/rank varied-text (2,560 out)** | 28,948 tok/s (905/chip, 28.3/user, 116.1 ms) | **31,925 tok/s** (**998/chip**, **31.2/user**, **103.9 ms**) |
| **64 seqs/rank (2,048 conc, 6,144 out)** | 51,024 tok/s (1,594/chip, 24.9/user, 177.1 ms) | **54,709 tok/s** (**1,710/chip**, **26.7/user**, **162.7 ms**) |
| **96 seqs/rank (3,072 conc, 4,096 out)** | 52,616 tok/s (1,644/chip, 17.1/user, 252.3 ms) | **55,136 tok/s** (**1,723/chip**, 18.0/user, **249.7 ms**) |

## Pass Criteria

- `sanity.py` prints `2+2 x4 -> ['4', '4', '4', '4']` and `USA states=50/50`.
  - For `MODE=bitexact` and `MODE=lowlat`: `chars=1205 sha256=3735fbc3e252`.
  - For `MODE=maxspeed`: `chars=1926 sha256=4dd1dca1d336`.
- `/dev/shm/mh_decode.log` on `d0` shows `capacity=512, coalesce_peer_push=False` (`capacity=256` for `lowlat`), `fp4_b11_mode=0` (`1` for `maxspeed`), and zero `Traceback` / Pallas / VMEM errors.
- **Prefix caching note:** DSv4.1's hybrid KV groups have an LCM block size of `1024` tokens and the final prompt token is never cached (`max_hit = floor((len - 1) / 1024) * 1024`), so prefix hits require prompt lengths `>= 1025` tokens (`ctx=1000` always reports `cached_tokens=0`). Verify with `python3 /workspace/vllm-torchtpu/benchmarks/dsv41_tpu7x/scripts/mh/prefix_cache_probe.py`.
