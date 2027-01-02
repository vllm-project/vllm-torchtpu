# Multi-Host Serving

When a model or parallelism configuration spans multiple TPU VM hosts in a pod slice (for example, `v7x-16`, `v7x-32`, `v7x-64`, or `v6e-16`), `vllm-torchtpu` coordinates the hosts across the high-speed Inter-Chip Interconnect (ICI) mesh.

`vllm-torchtpu` supports two multi-host execution backends controlled by `TPU_MULTIHOST_BACKEND`:

1. **Multiprocessing (`mp`) Backend (Default)**: Each TPU host runs its own `vllm serve` process and exchanges slice addresses over a `torch.distributed` `TCPStore` rendezvous (`src/vllm_torchtpu/distributed/tpu_mp_multihost.py`). No Ray cluster is required.
2. **Ray (`ray`) Backend (`TPU_MULTIHOST_BACKEND=ray`)**: A Ray cluster spans all TPU hosts in the slice, and a single `vllm serve` driver on the head node schedules `RayDistributedExecutorV2` workers across the cluster.

---

## Option 1: Native Multiprocessing (`mp`) Multi-Host Backend

The `mp` backend supports two multi-host deployment modes without Ray:

### Mode A: Multi-Node Tensor / Pipeline / Context Parallelism (`--nnodes`)

When TP, PP, or PCP spans multiple hosts (`--nnodes N`), launch `vllm serve` on every host in the slice. Host 0 serves the OpenAI HTTP entrypoint, while ranks `1..N-1` pass `--headless`:

=== "Host 0 (Leader)"

    ```bash
    vllm serve Qwen/Qwen3.5-397B-A17B \
      --tensor-parallel-size 16 \
      --enable-expert-parallel \
      --nnodes 2 \
      --node-rank 0 \
      --master-addr <HOST_0_INTERNAL_IP> \
      --master-port 29500 \
      --port 8000
    ```

=== "Host 1..N-1 (Headless Workers)"

    ```bash
    vllm serve Qwen/Qwen3.5-397B-A17B \
      --tensor-parallel-size 16 \
      --enable-expert-parallel \
      --nnodes 2 \
      --node-rank 1 \
      --master-addr <HOST_0_INTERNAL_IP> \
      --master-port 29500 \
      --headless
    ```

#### Pipeline over several slices

With `--additional-config '{"pp_slices": D}'`, a pipeline spans `D` TPU slices, which share no ICI, of `--nnodes` / `D` consecutive hosts each; a list such as `[4, 2]` gives the stages of each slice in pipeline order instead, adding up to `--pipeline-parallel-size`, as long as every slice covers whole hosts. Node ranks run slice by slice, and each slice starts as a deployment of its own hosts. The hand-off from the last stage of one slice to the first stage of the next goes over TCP. Data parallelism, the Ray backend, KV transfer connectors (KV offloading included) and speculative decoding are not supported.

Before launching:

- Pass the same `pp_slices` on every host; the hosts compare it at start-up and stop on a mismatch.
- Every worker keeps a client to the start-up rendezvous store on host 0, at `--master-port` + 1, and the first host of each slice of several hosts listens on `--master-port`.
- The hand-off connects to a port the receiving host picks, over plain TCP without authentication, and the rendezvous store holds pickled values that its clients load: run the slices on a trusted network.

Two slices of one host each:

=== "Host 0 (Leader)"

    ```bash
    vllm serve Qwen/Qwen3.5-35B-A3B-FP8 \
      --pipeline-parallel-size 8 \
      --no-async-scheduling \
      --additional-config '{"pp_slices": 2}' \
      --nnodes 2 \
      --node-rank 0 \
      --master-addr <HOST_0_INTERNAL_IP> \
      --master-port 29500 \
      --port 8000
    ```

=== "Host 1 (Headless Worker)"

    ```bash
    vllm serve Qwen/Qwen3.5-35B-A3B-FP8 \
      --pipeline-parallel-size 8 \
      --no-async-scheduling \
      --additional-config '{"pp_slices": 2}' \
      --nnodes 2 \
      --node-rank 1 \
      --master-addr <HOST_0_INTERNAL_IP> \
      --master-port 29500 \
      --headless
    ```

### Mode B: Multi-Host Data Parallelism (`--data-parallel-size`)

When `data_parallel_size` is wider than `data_parallel_size_local` (for example, `DP=16` across two 8-device TPU v7x hosts with `DP_LOCAL=8`), each host runs `vllm serve` for its local slice of DP ranks:

=== "Host 0 (`--data-parallel-start-rank 0`)"

    ```bash
    vllm serve Qwen/Qwen3.5-397B-A17B \
      --tensor-parallel-size 1 \
      --data-parallel-size 16 \
      --data-parallel-size-local 8 \
      --data-parallel-start-rank 0 \
      --data-parallel-address <HOST_0_INTERNAL_IP> \
      --data-parallel-rpc-port 13345 \
      --enable-expert-parallel \
      --port 8000
    ```

=== "Host 1 (`--data-parallel-start-rank 8`)"

    ```bash
    vllm serve Qwen/Qwen3.5-397B-A17B \
      --tensor-parallel-size 1 \
      --data-parallel-size 16 \
      --data-parallel-size-local 8 \
      --data-parallel-start-rank 8 \
      --data-parallel-address <HOST_0_INTERNAL_IP> \
      --data-parallel-rpc-port 13345 \
      --enable-expert-parallel \
      --headless
    ```

During `VllmConfig` initialization, `vllm-torchtpu` automatically runs a `TCPStore` rendezvous across all hosts to populate `TORCH_TPU_SLICEBUILDER_ADDRESSES` and `TORCH_TPU_TOPOLOGY` for the full multi-host ICI mesh, or for each host's own slice of a pipeline over several slices.

---

## Option 2: Ray (`ray`) Multi-Host Backend on GCE

Set `TPU_MULTIHOST_BACKEND=ray` to use the Ray distributed executor across multiple TPU VMs. The instructions below are included from `examples/multihost/README.md`:

---8<--- "examples/multihost/README.md:5"

---

## Multi-Slice Ray Clusters

When a Ray cluster contains more than one TPU slice, including multiple single-host TPU nodes, every slice must carry the `ray.io/tpu-slice-name` node label. Without `ray.io/tpu-slice-name`, `RayDistributedExecutorV2` treats all alive TPU nodes as one slice and rejects engines whose `world_size * data_parallel_size` does not match the cluster total. When slices are labeled, `RayDistributedExecutorV2` scopes host discovery, topology derivation, and standalone placement groups to one target slice:

- Host discovery filters `ray.nodes()` to the target slice resolved from the placed placement group bundles, or from the driver node when creating a standalone placement group. Placement groups that span multiple slices or mix labeled and unlabeled nodes fail before actor spawn.
- For off-slice drivers such as Ray Serve or Ray Data LLM passing an external placement group pinned with `bundle_label_selector` or `SlicePlacementGroup`, `TORCH_TPU_TOPOLOGY` is derived from the target slice's `ray.io/accelerator-type` and `ray.io/tpu-topology` labels when running across the full slice. On-slice drivers keep their existing `TORCH_TPU_TOPOLOGY` environment setting, and unlabeled clusters keep the LWS and IP-sort fallback.
- When topology resolution falls back to `get_tpu_multihost_topology` (for example, when `ray.io/tpu-topology` is missing or `world_size * data_parallel_size` differs from the target slice's chip count), the executor derives the TPU generation from `ray.io/accelerator-type` so CPU-only or heterogeneous TPU drivers select the target slice's map when `TORCH_TPU_TOPOLOGY` is unset.
- Multi-host slices and data parallel runs with `dp_size > 1` require `world_size * data_parallel_size` to match the target slice's chip count, and all DP engines must run on the same TPU slice.
- Host discovery reads only TPU hosts currently registered in GCS at launch time; booting slices whose hosts have not all joined fall back to `get_tpu_multihost_topology` rather than guessing from a partial host count.

---

## Option 3: Kubernetes LeaderWorkerSet (LWS) and Bare-Metal IPv6 Clusters

On bare-metal or on-prem Kubernetes clusters managed by [LeaderWorkerSet (LWS)](https://lws.sigs.k8s.io/), GCE instance metadata is unavailable and pods may communicate over IPv6. Both the `mp` and `ray` multi-host backends support LWS deployments using the orchestrator-injected `LWS_LEADER_ADDRESS` and `LWS_WORKER_INDEX` environment variables:

- **Worker identity without GCE metadata**: When `LWS_WORKER_INDEX` or `LWS_LEADER_ADDRESS` is set, `tpu_info.get_node_worker_id()` reads `TPU_WORKER_ID`, then `LWS_WORKER_INDEX` (defaulting to `0` when only `LWS_LEADER_ADDRESS` is set), and `tpu_info.get_node_name()` reads `TPU_NAME` or falls back to `socket.gethostname()`, so neither lookup queries the GCE metadata server. Both values only appear in the startup log. The TPU type is detected from `TPU_ACCELERATOR_TYPE`, then local VFIO sysfs, then GCE metadata.
- **Host order**: With `mp`, hosts are ordered by `--node-rank` (or `--data-parallel-start-rank` for multi-host DP). With `ray`, hosts are ordered by the `ray.io/tpu-worker-id` node label (when contiguous `0..N-1`); when that label is missing and `LWS_LEADER_ADDRESS` is set, by each node's `LWS_WORKER_INDEX` (when contiguous `0..N-1`); otherwise by node IP, with a warning that the order may not match the ICI topology.
- **IPv6 slicebuilder hostnames**: Because TorchTPU currently parses `TORCH_TPU_SLICEBUILDER_ADDRESSES` on `:` (tracked in `google-pytorch/torch_tpu#7040`), each IPv6 host resolves and publishes its own colon-free, forward-resolvable, non-loopback hostname (LWS pod DNS from `LWS_LEADER_ADDRESS` + `LWS_WORKER_INDEX`, this host's `TPU_WORKER_HOSTNAMES` entry at `TPU_WORKER_ID`, local FQDN/hostname, or reverse DNS PTR). With `mp`, each peer publishes its hostname alongside its IP in the `TCPStore` rendezvous and validates all published hostnames; with `ray`, the driver probes each remote node once (failing startup if the probe fails or times out after 120 s), each probe also resolves the driver's hostname, and the driver validates all published hostnames. Validation rejects loopback or duplicate hostnames and verifies that every hostname resolves to a non-loopback address (retrying up to 30 s for DNS propagation). When `TORCH_TPU_SLICEBUILDER_ADDRESSES` is already set on the `RayDistributedExecutorV2` driver, on single-slice multi-host `mp` (`prepare_mp_multihost_env`), or on multi-host DP without Ray (`prepare_mp_multihost_dp_env`), it takes precedence over the derived list, skips IPv6 hostname resolution and DNS validation, and checks that the comma-separated list has one non-empty entry per TPU device in the slice. On `ray`, if `LWS_LEADER_ADDRESS` ordering is still needed without `ray.io/tpu-worker-id`, remote probes read only `LWS_WORKER_INDEX` and skip hostname resolution. On `mp`, every host must export the same value (checked at the `TCPStore` rendezvous; mismatched values or presets set on only a subset of hosts fail startup), and sliced `pp_slices` pipelines continue to derive per-slice addresses instead.
- **Ray rendezvous endpoint override (`additional_config`)**: When running non-DP Ray (`TPU_MULTIHOST_BACKEND=ray`, `data_parallel_size == 1`), `--additional-config '{"tpu_ray_rendezvous": {"master_addr": "<host>", "master_port": <port>}}'` overrides the derived `MASTER_ADDR` (`host_order[0]`) and `MASTER_PORT` (random open port) forwarded to every worker. Startup validation (`TpuPlatform.check_and_update_config()`) rejects non-default `tpu_ray_rendezvous` values on non-Ray backends (`TPU_MULTIHOST_BACKEND != "ray"`) or when `data_parallel_size > 1` (Ray DP derives the shared slice rendezvous from `host_order[0]` and `TORCH_TPU_DP_MASTER_PORT`), and `RayDistributedExecutorV2._init_executor()` rejects loopback `master_addr` values on a multi-host slice.
- **Kubernetes device-plugin `TPU_VISIBLE_DEVICE_PATHS`**: `libtpu` prioritizes `TPU_VISIBLE_DEVICE_PATHS` over `TPU_VISIBLE_CHIPS` and opens every listed path in each worker process. `TPUWorker` clears `TPU_VISIBLE_DEVICE_PATHS` whenever multiple slice ranks share a host, more than one path is listed, or `VLLM_TPU_DEVICE_ORDER`, `TPU_LOCAL_RANK_OFFSET`, or `DEBUG_TPU_LOCAL_RANK_OFFSET` is set (under `external_launcher`, a single launcher-pinned path is preserved).

### Known Limitations

- **Ray resource over-counting on privileged SR-IOV pods**: On privileged bare-metal pods where `/dev/vfio` exposes SR-IOV management functions alongside compute VFs, Ray's automatic TPU resource detection can over-report device counts (tracked in `ray-project/ray#68548`). `RayDistributedExecutorV2` fails fast when the driver's own node over-reports (other hosts are not checked); start Ray on every host with an explicit TPU count, for example `ray start --resources '{"TPU": <usable_chips_per_host>}' ...`.
- **No sub-host partitioning via multi-path `TPU_VISIBLE_DEVICE_PATHS` with `TP > 1`**: Because `TPUWorker` clears pod-wide `TPU_VISIBLE_DEVICE_PATHS` when more than one rank shares a host or multiple paths are present (under `external_launcher`, a single launcher-pinned path is preserved), do not rely on a multi-path `TPU_VISIBLE_DEVICE_PATHS` list to partition a single host across concurrent `TP > 1` servers. Use separate pods or explicit `TPU_LOCAL_RANK_OFFSET` instead.
- **Unique forward-resolvable hostnames required on IPv6 slices**: Every host in an IPv6 slice must resolve to a distinct, non-loopback, colon-free hostname reachable by all peers; duplicate or loopback hostnames are rejected at startup.

---

## Option 4: External Launcher (`distributed_executor_backend="external_launcher"`)

When an external launcher such as `torchrun` spawns and pins one process per TPU core (for example in offline `LLM` jobs or RL rollouts), pass `distributed_executor_backend="external_launcher"`. For `world_size == 1`, `TpuPlatform` falls back to `uni`; for `world_size > 1`, vLLM keeps `ExecutorWithExternalLauncher` with DP-global `RANK` and `WORLD_SIZE`.

### Example (`torchrun` on one 8-core host, DP=2 x TP=4)

```bash
eval "$(python3 -m torch.tpu.distributed)"
export TORCH_TPU_TOPOLOGY TORCH_TPU_SLICEBUILDER_ADDRESSES
torchrun --standalone --nnodes=1 --nproc-per-node=8 your_script.py
```

Inside `your_script.py`, construct `LLM(..., distributed_executor_backend="external_launcher", tensor_parallel_size=4, data_parallel_size=2)`.

### Required Launcher Environment Variables

The launcher must export these variables into every worker process:

- `RANK`, `LOCAL_RANK`, `LOCAL_WORLD_SIZE` (`WORLD_SIZE` is always set from `ParallelConfig.world_size`)
- `MASTER_ADDR`, `MASTER_PORT`
- `TORCH_TPU_TOPOLOGY`, `TORCH_TPU_SLICEBUILDER_ADDRESSES`

### Unsupported Options

The following combinations are rejected at startup with `NotImplementedError`:

- Pipeline parallelism (`--pipeline-parallel-size > 1`, including `additional_config["pp_slices"]`)
- Single-host multi-port DP (`additional_config["tpu_multiport_dp"]`)
- Ray multihost backend (`TPU_MULTIHOST_BACKEND=ray`)

Setting `additional_config["tpu_cpu_pinning"]["engine"]` to anything other than `"off"` is also rejected at startup with `SlicePinError` because the worker runs inside EngineCore.

---

## EP Weight Filtering

When Expert Parallelism (`--enable-expert-parallel`) and `--enable-ep-weight-filter` are enabled without EPLB, `vllm-torchtpu` extends upstream EP weight filtering in `src/vllm_torchtpu/model_loader_patches.py` across both local-file and object-storage loaders so each rank reads only dense tensors and its own local expert shard:

- **`RunaiModelStreamerLoader` (`--load-format runai_streamer`)**: Parses safetensors headers up front and requests only the byte ranges of kept tensors from storage, avoiding streaming remote experts into host RAM.
- **`DefaultModelLoader`**: Replaces `should_skip_weight` with `_should_skip_weight_tpu` (matching `_EXPERT_WEIGHT_SUFFIXES`), skips tensors marked unused by `model.is_unused_checkpoint_weight` before reading them, and prefetches only local byte ranges when `--safetensors-load-strategy prefetch` is active.
- **Filtered suffixes**: Upstream `should_skip_weight` skips only `.weight` and `.weight_packed`. Because TPU quantized MoE methods consume per-expert weight scales strictly per local expert, `_EXPERT_WEIGHT_SUFFIXES` also filters `.weight_scale`, `.weight_scale_inv`, `.weight_scale_2`, `.weight_global_scale`, and `.scale`. The per-expert activation scale `.input_global_scale` is also filtered because `RoutedExperts.weight_loader` drops it for non-local experts and keeping a 4-byte scalar between skipped tensors splits contiguous skipped byte ranges in `RunaiModelStreamerLoader`. Per-expert activation scales needed globally (`.input_scale`) remain unfiltered on every rank.
