# Same-slice ICI transfers for Raiden P/D

Set `TPU_KV_RESHARD_TRANSPORT=ici` on both roles to move matching GLM MLA/DSA
cache pages between prefill and decode on one slice. In the 4+4 layout
each host runs one serving role across four chips (eight logical ranks).
Each role has four data-parallel replicas, two TP/DCP ranks per replica,
and expert parallelism across its eight ranks. The serving roles can run
different model steps. Only page transfers span both roles.

| Scope | Participants | Purpose |
| --- | --- | --- |
| Slice | 16 ranks, producer ranks 0–7 then consumer ranks 8–15 | Point-to-point KV transfer |
| One role | 8 ranks, local rank = `2 * dp_rank + tp_rank` | Model mesh and expert parallelism |
| One request | The selected source and destination replica, 2 shards each | Shard 0 sends to shard 0 and shard 1 to shard 1. The source registration retires after both sends. |

A small GLM can also run with independent TP1/DP1 replicas. For the
sharded configuration below, launch **one server per host**, with all four
DP replicas local to that server. Use the same ordered slicebuilder
endpoints on both hosts. The examples assume IPv4 or DNS hostnames.
Supervise both hosts together. A peer lost inside a native device send or
`Work.wait()` can stop the producer before it reaches another polling
deadline. On a stalled worker, the supervisor must terminate and restart
both roles.

## Launch a sharded role

Set `P_HOST`, `D_HOST`, the provisioned `TORCH_TPU_TOPOLOGY`, `MODEL`,
`ROLE` (producer or consumer) and the model recipe's `BLOCK_SIZE`. Set
`INTERLEAVE` to the same value on both roles (4 in the campaign).
Pass any checkpoint-specific kernel, quantization, loading and compilation
arguments through the existing serving recipe. For a warm qualification,
preflight caches from the installed plugin revision for **both role
assignments** on every host. This patch changes files included in the native
compile hash, including for ordinary Raiden serving.

```bash
set -eu
: "${P_HOST:?}" "${D_HOST:?}" "${TORCH_TPU_TOPOLOGY:?}"
: "${MODEL:?}" "${ROLE:?}" "${BLOCK_SIZE:?}"
INTERLEAVE=${INTERLEAVE:-4}

export TPU_KV_RESHARD_TRANSPORT=ici TPU_RAIDEN_GLM_ADMISSION=1
export TPU_USE_RAIDEN_KV_CACHE_MANAGER=1 TPU_RAIDEN_DST_SHARDS=2
export TPU_RAIDEN_TRANSFER_PARALLELISM=2 TPU_RAIDEN_INLINE_LOAD=0
export TPU_RAIDEN_RESHARD_IMPL=store VLLM_WORKER_MULTIPROC_METHOD=spawn
export TPU_RAIDEN_JOB_NAME="$ROLE" TPU_RAIDEN_ENGINE_ID="$ROLE"
export TPU_RAIDEN_RESHARD_PORT_BASE=27000
export TPU_RAIDEN_STORE_DISPATCH_PORT_BASE=27100
case "$ROLE" in
    producer) export TPU_RAIDEN_ADVERTISE_HOST="$P_HOST" ;;
    consumer) export TPU_RAIDEN_ADVERTISE_HOST="$D_HOST" ;;
    *) exit 2 ;;
esac
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:-} --xla_jf_emit_global_barrier_at_start=false"
export MASTER_PORT=29500
unset TORCH_TPU_DEVICES_PER_HOST
export P_HOST D_HOST TORCH_TPU_TOPOLOGY
TORCH_TPU_SLICEBUILDER_ADDRESSES=$(python - <<'PY'
import os
n = 8
print(",".join(f"{host}:{8070+i}" for host in
               (os.environ["P_HOST"], os.environ["D_HOST"]) for i in range(n)))
PY
)
export TORCH_TPU_SLICEBUILDER_ADDRESSES

KV_CONFIG=$(printf '{"kv_connector":"TPURaidenConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_connector","kv_role":"kv_%s","kv_load_failure_policy":"fail","kv_connector_extra_config":{"ici_store_port":29750,"destination_decode_context_parallel_size":2,"destination_cp_kv_cache_interleave_size":%d}}' "$ROLE" "$INTERLEAVE")
vllm serve "$MODEL" --served-model-name ici-fixture --port 8000 \
    --tensor-parallel-size 2 --decode-context-parallel-size 2 \
    --data-parallel-size 4 --data-parallel-size-local 4 --enable-expert-parallel \
    --cp-kv-cache-interleave-size "$INTERLEAVE" --block-size "$BLOCK_SIZE" \
    --no-enable-prefix-caching --kv-transfer-config "$KV_CONFIG" "$@"
```

Pass additional model flags as script arguments. Choose free ports for each
local service. The producers' rank zero owns the ICI TCPStore (29750 in the
example). A separate native bootstrap port (29500) and one peer endpoint per
device must also be available. The in-process Raiden stores use 27000–27003 and
27100–27103 on each role host. Each model worker must log
`Raiden ICI ready` once with a distinct slice rank before
sending traffic.

## Verify a handoff

Take the consumer's local greedy result as the reference. Then submit the
same prompt to the producer and pass its returned KV parameters to the
consumer. Use a prompt spanning several KV pages and an output length that
covers multiple decode steps. This example uses deterministic token IDs
and disables prefix caching at launch.

```bash
export P_URL="http://$P_HOST:8000" D_URL="http://$D_HOST:8000" BLOCK_SIZE
python - <<'PY'
import os
import uuid
import requests

# One more page than the 16-page transfer chunk, with a partial tail.
prompt = [71, 72] * (16 * int(os.environ["BLOCK_SIZE"]) + 1) + [73]
request_id = uuid.uuid4().hex
def post(role, rid, dp, **extra):
    response = requests.post(os.environ[role] + "/v1/completions",
        headers={"X-Request-Id": rid, "X-data-parallel-rank": str(dp)},
        json={"model": "ici-fixture", "prompt": prompt, "max_tokens": 12,
              "temperature": 0, "return_token_ids": True, "ignore_eos": True, **extra},
        timeout=180)
    response.raise_for_status()
    return response.json()

for src_dp in range(4):
    dst_dp = (src_dp + 1) % 4
    rid = f"{request_id}-{src_dp}"
    reference = post("D_URL", rid + "-local", dst_dp)
    source = post("P_URL", rid, src_dp, max_tokens=1)
    params = source["kv_transfer_params"]
    assert params["src_data_replica_idx"] == src_dp and params["num_tokens"] > 0
    moved = post("D_URL", rid, dst_dp, kv_transfer_params=params)
    a, b = reference["choices"][0]["token_ids"], moved["choices"][0]["token_ids"]
    prefill_first = source["choices"][0]["token_ids"]
    assert len(a) == 12 and a == b and prefill_first == a[:1], (
        src_dp, dst_dp, prefill_first, a, b)

    print("matching decode tokens", src_dp, dst_dp, params["uuid"], a)
PY
```

Require `Raiden ICI send complete` on the producer and
`Raiden ICI receive complete` on the consumer on both TP shards for that
UUID. With prefix caching enabled, seed only a strict prefix on the chosen
consumer and check that the suffix still transfers. Verify separately that
one role can continue to generate while the other stays idle.

Compare against a verified reference using the same checkpoint, input and
sampling settings. For a transport timing comparison, hold topology and
page geometry fixed. Stock Raiden admission on this revision does not
support the full 4+4 layout. A differently sharded run cannot isolate
transport performance.
