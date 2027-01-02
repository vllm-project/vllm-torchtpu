# KV Offload Peer-Read Hook

`TPURaidenOffloadingConnector` exposes a scheduler-side peer-read hook
(`set_peer_read_hook`) so an out-of-tree connector subclass can restrict which
global-registry peers a request may read `REMOTE` KV blocks from — for example,
when an external router attaches per-request `kv.fetch` hints in
`req_context.kv_hints` or `req_context.kv_transfer_params`.

Without a hook installed, every local miss queries the global registry (when
`global_registry_address` is configured) and accepts `REMOTE` hits from any
peer.

## Out-of-Tree Subclass Wiring

Subclass `TPURaidenOffloadingConnector` and install the hook in `__init__` via
`self.set_peer_read_hook(...)`. On workers, `set_peer_read_hook` is a no-op; on
the scheduler role, it forwards directly to the underlying
`RaidenOffloadingManager`.

**Class name requirement:** Define the subclass directly as
`TPURaidenOffloadingConnector` and load it with `kv_connector_module_path`
(which `KVConnectorFactory.get_connector_class` prioritizes over its built-in
registry). `TpuPlatform.check_and_update_config` rejects any `kv_connector`
name outside its supported connector set, `vllm-torchtpu` enables offloading
patches and validation by matching `"TPURaidenOffloadingConnector"`, and
`MultiConnector` keys per-connector stats by `c.__class__.__name__` against the
registered connector name — so defining the class name directly (rather than
aliasing a differently named subclass) keeps `MultiConnector` stats working too.

```python
from collections.abc import Collection

from vllm.v1.kv_offload.base import ReqContext
from vllm_torchtpu.offload.raiden_connector import (
    TPURaidenOffloadingConnector as _BaseConnector,
)


def _allowed_peers(req_context: ReqContext) -> Collection[str] | None:
    # Return None for all peers, an empty collection to skip the global
    # registry for this request, or the allowed peer store names.
    params = req_context.kv_transfer_params
    if params is None:
        return None
    if not isinstance(params, dict):
        return set()
    peers = params.get("allowed_peers")
    if peers is None:
        return None
    if not isinstance(peers, list) or not all(isinstance(p, str) for p in peers):
        return set()
    return set(peers)


class TPURaidenOffloadingConnector(_BaseConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.set_peer_read_hook(_allowed_peers)
```

Load the subclass through `--kv-transfer-config` (set `PYTHONHASHSEED` to the
same value across every replica whenever `global_registry_address` is enabled):

```json
{
  "kv_connector": "TPURaidenOffloadingConnector",
  "kv_connector_module_path": "my_pkg.my_connector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "cpu_bytes_to_use": 1073741824,
    "global_registry_address": "registry-host:50051",
    "store_server_ip": "<pod IP>",
    "raiden_job_name": "<pod IP>"
  }
}
```

When running under `TPUMultiConnector`, configure the offload child entry in
`kv_connector_extra_config["connectors"]` with
`"kv_connector": "TPURaidenOffloadingConnector"` and
`"kv_connector_module_path": "my_pkg.my_connector"`; the child subclass
installs the hook in its own `__init__`.

## Hook Contract

```python
PeerReadHook = Callable[[ReqContext], Collection[str] | None]
```

- **Evaluation & caching:** `RaidenOffloadingManager.on_new_request()` invokes
  the hook once per request and stores the result on `req_context` via
  `ReqContext.set_state()`. Any non-`None` collection is frozen into a
  `frozenset[str]`, so `lookup()` never re-invokes the hook and later mutations
  to a returned collection have no effect. Pass `None` to `set_peer_read_hook`
  to restore the default allow-all behavior for subsequent requests.
- **Return values:**
  - `None`: allow `REMOTE` hits from any peer (subject to
    `global_registry_address` being enabled).
  - Empty collection (`set()`, `frozenset()`, `()`): disallow all peer reads
    and skip the global registry query (`enable_global=False`) for this
    request.
  - Non-empty collection of store names: query the global registry and accept
    `REMOTE` hits only from peers whose base store name is in the collection.
- **Store name & DP suffix:** Peer identity is matched against
  `block.raiden_id.job_name` with the `-dp<rank>` suffix stripped whenever
  `block.raiden_id.data_replica_idx != 0` (matching the suffix
  `TPURaidenStoreOffloadingSpec` appends for non-zero DP ranks). Hooks should
  return the configured `raiden_job_name` (such as the pod IP) without a
  `-dp<rank>` suffix. Note that `tpu_sync`'s `RaidenBlockId` does not expose
  remote peer store IPs directly, so matching by pod IP relies on setting
  `raiden_job_name` to the pod IP.
- **Local and storage tiers:** Local host DRAM (`HOST`, `HOST_AND_HBM`) and
  secondary storage (`SHARED_STORAGE`) hits are never blocked by the hook. When
  secondary storage is configured (`secondary_backend_configs` is non-empty)
  and a `REMOTE` hit is denied, `lookup()` re-probes with
  `enable_global=False` so `SHARED_STORAGE` hits are served rather than hidden
  behind the denied peer.
- **Error handling:** Hooks must validate untrusted or client-supplied fields
  (such as `req_context.kv_transfer_params`) and return a safe fallback (for
  example, `set()`) instead of raising. `RaidenOffloadingManager.on_new_request()`
  does not catch hook exceptions, and an uncaught exception from
  `Scheduler.add_request()` stops the engine core process.
- **Per-request stash isolation:** `lookup()` stashes `REMOTE` and
  `SHARED_STORAGE` slices keyed by `req_context.req_id` (cleared in
  `on_request_finished()` and `on_schedule_end()`), `prepare_load()` consumes
  only the calling request's stash and records its pending slices under
  `req_context.req_id`, and `submit_load_job()` or `abandon_load()` consumes
  only that request's pending slices (keeping queued staged parts intact even if
  `on_request_finished()` fires first).
