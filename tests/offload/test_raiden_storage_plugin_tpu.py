# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""TPU integration test for out-of-tree Raiden storage plugins.

Compiles a minimal file-backed storage plugin implementing TPU Raiden's C ABI
v1 (`raiden_storage_plugin_abi.h`), starts `TPURaidenStoreOffloadingSpec`'s
manager and worker against it with no `raiden_storage_path`, saves a KV block
from TPU HBM into the plugin, restarts a fresh manager and worker with an empty
host DRAM pool, and reads the block back into TPU HBM bit-exact.

Runs on a single local TPU chip; skips when no TPU, no `tpu-sync-torch` wheel,
or no C compiler is available.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tests.distributed.tpu_test_utils import run_in_isolated_process

pytestmark = pytest.mark.tpu_test

# Minimal C ABI v1 file-backed plugin matching
# tpu_sync/kv_cache_offload/backends/plugin/raiden_storage_plugin_abi.h.
_TEST_PLUGIN_C_SOURCE = r"""
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define RAIDEN_STORAGE_PLUGIN_ABI_VERSION 1

typedef enum RaidenStatusCode {
  RAIDEN_STATUS_OK = 0,
  RAIDEN_STATUS_INVALID_ARGUMENT = 3,
  RAIDEN_STATUS_NOT_FOUND = 5,
  RAIDEN_STATUS_RESOURCE_EXHAUSTED = 8,
  RAIDEN_STATUS_INTERNAL = 13,
  RAIDEN_STATUS_DATA_LOSS = 15,
} RaidenStatusCode;

typedef struct RaidenPluginProperty {
  const char* key;
  const char* value;
} RaidenPluginProperty;

typedef struct RaidenPluginConfig {
  const RaidenPluginProperty* properties;
  size_t num_properties;
} RaidenPluginConfig;

typedef struct RaidenParallelismConfig {
  int32_t tp_size;
  int32_t tp_rank;
  int32_t pcp_size;
  int32_t pcp_rank;
  int32_t pp_size;
  int32_t pp_rank;
} RaidenParallelismConfig;

_Static_assert(sizeof(RaidenParallelismConfig) == 24,
               "RaidenParallelismConfig size mismatch");

typedef struct RaidenBlockKey {
  const uint8_t* block_hash;
  size_t block_hash_len;
  const char* resolved_key;
  size_t resolved_key_len;
  int64_t offset;
  int64_t size;
} RaidenBlockKey;

typedef struct RaidenHostSlice {
  void* ptr;
  size_t size;
  int32_t fd;
  int64_t offset;
} RaidenHostSlice;

typedef struct RaidenBlockIoDesc {
  RaidenBlockKey key;
  const RaidenHostSlice* slices;
  size_t num_slices;
  size_t total_bytes;
} RaidenBlockIoDesc;

typedef void (*RaidenIoCompletionCallback)(void* user_data,
                                           RaidenStatusCode status,
                                           const char* error_msg);

typedef void (*RaidenBatchExistsCallback)(void* user_data,
                                          const RaidenStatusCode* statuses,
                                          const uint8_t* exists,
                                          size_t num_keys,
                                          const char* error_msg);

typedef struct RaidenStorageOutofTreePluginV1 {
  uint32_t abi_version;
  uint32_t struct_size;
  const char* type_name;
  RaidenStatusCode (*create)(const RaidenPluginConfig* config,
                             const RaidenParallelismConfig* parallelism,
                             void** out_ctx, char* err_buf, size_t err_buf_len);
  void (*destroy)(void* ctx);
  RaidenStatusCode (*register_shm_arena)(void* ctx, int fd, void* base_ptr,
                                         size_t size_bytes, int64_t fd_offset,
                                         char* err_buf, size_t err_buf_len);
  RaidenStatusCode (*map_key)(void* ctx, const uint8_t* block_hash,
                              size_t block_hash_len,
                              const RaidenParallelismConfig* parallelism,
                              char* out_resolved_key,
                              size_t out_resolved_key_capacity,
                              size_t* out_resolved_key_len, int64_t* out_offset,
                              int64_t* out_size, char* err_buf,
                              size_t err_buf_len);
  void (*write_async)(void* ctx, const RaidenBlockIoDesc* desc,
                      RaidenIoCompletionCallback callback, void* user_data);
  void (*read_async)(void* ctx, const RaidenBlockIoDesc* desc,
                     RaidenIoCompletionCallback callback, void* user_data);
  void (*batch_exists_async)(void* ctx, const RaidenBlockKey* keys,
                             size_t num_keys,
                             RaidenBatchExistsCallback callback,
                             void* user_data);
} RaidenStorageOutofTreePluginV1;

typedef struct TestPluginContext {
  char plugin_dir[1024];
  RaidenParallelismConfig parallelism;
} TestPluginContext;

static void write_err(char* buf, size_t len, const char* msg) {
  if (buf != NULL && len > 0) {
    snprintf(buf, len, "%s", msg);
  }
}

static size_t format_hex(const uint8_t* data, size_t len, char* out,
                         size_t cap) {
  static const char kHex[] = "0123456789abcdef";
  size_t needed = len * 2;
  if (needed >= cap) {
    return 0;
  }
  for (size_t i = 0; i < len; ++i) {
    out[i * 2] = kHex[(data[i] >> 4) & 0xF];
    out[i * 2 + 1] = kHex[data[i] & 0xF];
  }
  out[needed] = '\0';
  return needed;
}

static int build_object_path(const TestPluginContext* ctx,
                             const RaidenBlockKey* key, char* out,
                             size_t out_cap) {
  if (key->resolved_key != NULL && key->resolved_key_len > 0) {
    int n = snprintf(out, out_cap, "%s/%.*s", ctx->plugin_dir,
                     (int)key->resolved_key_len, key->resolved_key);
    return (n > 0 && (size_t)n < out_cap) ? 0 : -1;
  }
  if (key->block_hash != NULL && key->block_hash_len > 0) {
    char hex[512];
    if (format_hex(key->block_hash, key->block_hash_len, hex, sizeof(hex)) ==
        0) {
      return -1;
    }
    int n = snprintf(out, out_cap, "%s/%s.bin", ctx->plugin_dir, hex);
    return (n > 0 && (size_t)n < out_cap) ? 0 : -1;
  }
  return -1;
}

static RaidenStatusCode test_create(
    const RaidenPluginConfig* config,
    const RaidenParallelismConfig* parallelism, void** out_ctx, char* err_buf,
    size_t err_buf_len) {
  if (out_ctx == NULL) {
    write_err(err_buf, err_buf_len, "out_ctx is null");
    return RAIDEN_STATUS_INVALID_ARGUMENT;
  }
  TestPluginContext* ctx = calloc(1, sizeof(TestPluginContext));
  if (ctx == NULL) {
    write_err(err_buf, err_buf_len, "out of memory");
    return RAIDEN_STATUS_RESOURCE_EXHAUSTED;
  }
  if (parallelism != NULL) {
    ctx->parallelism = *parallelism;
  }
  if (config != NULL) {
    for (size_t i = 0; i < config->num_properties; ++i) {
      const char* k = config->properties[i].key;
      const char* v = config->properties[i].value;
      if (k != NULL && v != NULL && strcmp(k, "plugin_dir") == 0) {
        snprintf(ctx->plugin_dir, sizeof(ctx->plugin_dir), "%s", v);
      }
    }
  }
  if (ctx->plugin_dir[0] == '\0') {
    free(ctx);
    write_err(err_buf, err_buf_len, "plugin_dir property is required");
    return RAIDEN_STATUS_INVALID_ARGUMENT;
  }
  *out_ctx = ctx;
  return RAIDEN_STATUS_OK;
}

static void test_destroy(void* raw_ctx) { free(raw_ctx); }

static RaidenStatusCode test_map_key(
    void* raw_ctx, const uint8_t* block_hash, size_t block_hash_len,
    const RaidenParallelismConfig* parallelism, char* out_resolved_key,
    size_t out_resolved_key_capacity, size_t* out_resolved_key_len,
    int64_t* out_offset, int64_t* out_size, char* err_buf, size_t err_buf_len) {
  if (raw_ctx == NULL || block_hash == NULL || block_hash_len == 0) {
    write_err(err_buf, err_buf_len, "invalid map_key arguments");
    return RAIDEN_STATUS_INVALID_ARGUMENT;
  }
  const TestPluginContext* ctx = (const TestPluginContext*)raw_ctx;
  const RaidenParallelismConfig p =
      parallelism != NULL ? *parallelism : ctx->parallelism;
  char hex[512];
  if (format_hex(block_hash, block_hash_len, hex, sizeof(hex)) == 0) {
    write_err(err_buf, err_buf_len, "block_hash too long");
    return RAIDEN_STATUS_INVALID_ARGUMENT;
  }
  char key[640];
  int n = snprintf(key, sizeof(key), "%s_pp%d_pcp%d_tp%d.bin", hex, p.pp_rank,
                   p.pcp_rank, p.tp_rank);
  if (n <= 0 || (size_t)n >= sizeof(key)) {
    write_err(err_buf, err_buf_len, "failed to format key");
    return RAIDEN_STATUS_INTERNAL;
  }
  *out_resolved_key_len = (size_t)n;
  *out_offset = 0;
  *out_size = 0;
  if ((size_t)n > out_resolved_key_capacity) {
    write_err(err_buf, err_buf_len, "resolved key buffer too small");
    return RAIDEN_STATUS_RESOURCE_EXHAUSTED;
  }
  memcpy(out_resolved_key, key, (size_t)n);
  return RAIDEN_STATUS_OK;
}

static void test_write_async(void* raw_ctx, const RaidenBlockIoDesc* desc,
                             RaidenIoCompletionCallback callback,
                             void* user_data) {
  const TestPluginContext* ctx = (const TestPluginContext*)raw_ctx;
  if (ctx == NULL || desc == NULL) {
    callback(user_data, RAIDEN_STATUS_INVALID_ARGUMENT, "null ctx or desc");
    return;
  }
  char path[2048];
  char tmp_path[2064];
  if (build_object_path(ctx, &desc->key, path, sizeof(path)) != 0) {
    callback(user_data, RAIDEN_STATUS_INVALID_ARGUMENT, "bad object key");
    return;
  }
  snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
  FILE* fp = fopen(tmp_path, "wb");
  if (fp == NULL) {
    callback(user_data, RAIDEN_STATUS_INTERNAL, "failed to open temp file");
    return;
  }
  for (size_t i = 0; i < desc->num_slices; ++i) {
    const RaidenHostSlice* s = &desc->slices[i];
    if (s->size == 0) {
      continue;
    }
    if (s->ptr == NULL || fwrite(s->ptr, 1, s->size, fp) != s->size) {
      fclose(fp);
      remove(tmp_path);
      callback(user_data, RAIDEN_STATUS_INTERNAL, "failed to write slice");
      return;
    }
  }
  if (fclose(fp) != 0 || rename(tmp_path, path) != 0) {
    remove(tmp_path);
    callback(user_data, RAIDEN_STATUS_INTERNAL, "failed to commit file");
    return;
  }
  callback(user_data, RAIDEN_STATUS_OK, NULL);
}

static void test_read_async(void* raw_ctx, const RaidenBlockIoDesc* desc,
                            RaidenIoCompletionCallback callback,
                            void* user_data) {
  const TestPluginContext* ctx = (const TestPluginContext*)raw_ctx;
  if (ctx == NULL || desc == NULL) {
    callback(user_data, RAIDEN_STATUS_INVALID_ARGUMENT, "null ctx or desc");
    return;
  }
  char path[2048];
  if (build_object_path(ctx, &desc->key, path, sizeof(path)) != 0) {
    callback(user_data, RAIDEN_STATUS_INVALID_ARGUMENT, "bad object key");
    return;
  }
  FILE* fp = fopen(path, "rb");
  if (fp == NULL) {
    callback(user_data,
             errno == ENOENT ? RAIDEN_STATUS_NOT_FOUND : RAIDEN_STATUS_INTERNAL,
             "failed to open object file");
    return;
  }
  for (size_t i = 0; i < desc->num_slices; ++i) {
    const RaidenHostSlice* s = &desc->slices[i];
    if (s->size == 0) {
      continue;
    }
    if (s->ptr == NULL || fread(s->ptr, 1, s->size, fp) != s->size) {
      fclose(fp);
      callback(user_data, RAIDEN_STATUS_DATA_LOSS, "short read on slice");
      return;
    }
  }
  fclose(fp);
  callback(user_data, RAIDEN_STATUS_OK, NULL);
}

static void test_batch_exists_async(void* raw_ctx, const RaidenBlockKey* keys,
                                    size_t num_keys,
                                    RaidenBatchExistsCallback callback,
                                    void* user_data) {
  const TestPluginContext* ctx = (const TestPluginContext*)raw_ctx;
  if (num_keys == 0) {
    callback(user_data, NULL, NULL, 0, NULL);
    return;
  }
  RaidenStatusCode* statuses = calloc(num_keys, sizeof(RaidenStatusCode));
  uint8_t* exists = calloc(num_keys, sizeof(uint8_t));
  if (statuses == NULL || exists == NULL) {
    free(statuses);
    free(exists);
    callback(user_data, NULL, NULL, 0, "out of memory");
    return;
  }
  for (size_t i = 0; i < num_keys; ++i) {
    char path[2048];
    struct stat st;
    if (ctx == NULL ||
        build_object_path(ctx, &keys[i], path, sizeof(path)) != 0) {
      statuses[i] = RAIDEN_STATUS_INVALID_ARGUMENT;
      exists[i] = 0;
    } else {
      statuses[i] = RAIDEN_STATUS_OK;
      exists[i] = (stat(path, &st) == 0 && S_ISREG(st.st_mode)) ? 1 : 0;
    }
  }
  callback(user_data, statuses, exists, num_keys, NULL);
  free(statuses);
  free(exists);
}

static const RaidenStorageOutofTreePluginV1 kTestPluginVtable = {
    RAIDEN_STORAGE_PLUGIN_ABI_VERSION,
    sizeof(RaidenStorageOutofTreePluginV1),
    "test_plugin",
    test_create,
    test_destroy,
    NULL,
    test_map_key,
    test_write_async,
    test_read_async,
    test_batch_exists_async,
};

const RaidenStorageOutofTreePluginV1* raiden_storage_plugin_get_v1(void) {
  return &kTestPluginVtable;
}
"""


def _can_allocate_tpu_tensor() -> tuple[bool, str]:
    probe = (
        "import torch, torch_tpu\n"
        "x = torch.arange(16, dtype=torch.uint8, device='tpu')\n"
        "print(str(x.device), x.cpu().tolist())\n"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", probe],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        return False, f"TPU tensor probe timed out: {exc}"
    if result.returncode != 0:
        return False, f"TPU tensor probe exited with code {result.returncode}"
    return True, result.stdout.strip()


def _compile_test_plugin(build_dir: str) -> str:
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        pytest.skip("C compiler (gcc/cc) is unavailable to build test plugin")
    src_path = os.path.join(build_dir, "test_storage_plugin.c")
    so_path = os.path.join(build_dir, "libtest_storage_plugin.so")
    with open(src_path, "w", encoding="utf-8") as handle:
        handle.write(_TEST_PLUGIN_C_SOURCE)
    subprocess.run(
        [
            compiler,
            "-shared",
            "-fPIC",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            src_path,
            "-o",
            so_path,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return so_path


def _build_canonical_kv_caches(tpu_tensor, num_blocks: int):
    import torch
    from vllm.v1.kv_offload.base import (
        CanonicalKVCacheRef,
        CanonicalKVCaches,
        CanonicalKVCacheTensor,
    )

    storage = tpu_tensor.untyped_storage()
    page_size_bytes = storage.nbytes() // num_blocks
    int8_view = (
        torch.empty(0, dtype=torch.int8, device=tpu_tensor.device)
        .set_(storage)
        .view(num_blocks, page_size_bytes)
    )
    pool_tensor = CanonicalKVCacheTensor(
        tensor=int8_view, page_size_bytes=page_size_bytes
    )
    return CanonicalKVCaches(
        tensors=[pool_tensor],
        group_data_refs=[
            [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_size_bytes)]
        ],
    )


def _build_offload_spec(
    *,
    plugin_so: str,
    plugin_dir: str,
    controller_port: int,
    job_name: str,
    per_block_shape: tuple[int, ...],
    block_bytes: int,
):
    import torch

    from vllm_torchtpu.offload import raiden_store as rs

    config = SimpleNamespace(
        extra_config={
            "cpu_bytes_to_use": block_bytes * 4,
            "raiden_controller_port": controller_port,
            "raiden_job_name": job_name,
            "raiden_storage_type": "test_plugin",
            "raiden_storage_properties": {
                "dynamically_loaded_backend_path": plugin_so,
                "plugin_dir": plugin_dir,
            },
        },
        enable_kv_cache_events=False,
        groups=[SimpleNamespace(group_id=0, tokens_per_block=128)],
        cache=SimpleNamespace(tokens_per_hash=128, blocks_per_chunk=1),
        parallel=SimpleNamespace(
            tp_size=1, pp_size=1, pcp_size=1, dcp_size=1, world_size=1
        ),
        worker_kv_bytes_per_block=block_bytes,
        engine_id=job_name,
    )
    vllm_config = MagicMock()
    vllm_config.kv_events_config.enable_kv_cache_events = False
    vllm_config.model_config.is_hybrid = False
    vllm_config.model_config.model = "test/plugin-model"
    vllm_config.model_config.revision = None
    vllm_config.model_config.quantization = None
    vllm_config.cache_config.prefix_caching_hash_algo = "sha256"
    vllm_config.speculative_config = None
    vllm_config.parallel_config.data_parallel_rank = 0
    vllm_config.parallel_config.data_parallel_rank_local = 0
    vllm_config.parallel_config.data_parallel_index = 0
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=object())],
        kv_cache_tensors=[object()],
    )
    with (
        patch.object(
            rs,
            "resolve_kernel_geometry",
            return_value=(128, per_block_shape, torch.float32, 128),
        ),
        patch.object(rs, "resolve_block_major_contract", return_value=None),
        patch.object(rs, "derive_offload_namespace", return_value=b"\x01" * 16),
    ):
        return rs.TPURaidenStoreOffloadingSpec(config, vllm_config, kv_cache_config)


def _run_plugin_save_and_reload_on_tpu() -> None:
    import portpicker
    import torch
    import torch_tpu  # noqa: F401
    from vllm.v1.kv_offload.base import LookupResult, ReqContext, make_offload_key
    from vllm.v1.metrics.cache_hit_source import CacheHitSource

    from vllm_torchtpu.offload import raiden_store as rs
    from vllm_torchtpu.utils import synchronize_device, synchronize_tensors

    num_blocks = 4
    per_block_shape = (128, 2, 2, 128)
    block_bytes = 128 * 2 * 2 * 128 * 4
    key = make_offload_key(b"plugin_roundtrip_block_000000001", 0)
    coords = rs.StorageRankCoords(tp_rank=0, tp_size=1)

    with (
        tempfile.TemporaryDirectory() as tmp_dir,
        patch.dict(os.environ, {"PYTHONHASHSEED": "0"}),
        patch.object(
            rs,
            "resolve_kernel_geometry",
            return_value=(128, per_block_shape, torch.float32, 128),
        ),
        patch.object(rs, "worker_storage_rank_coords", return_value=coords),
    ):
        # Storage settings exported in the shell must not change the test;
        # patch.dict puts them back on exit.
        for name in list(os.environ):
            if name == "RAIDEN_SHM_KEY" or name.startswith("RAIDEN_STORAGE_"):
                del os.environ[name]

        plugin_so = _compile_test_plugin(tmp_dir)
        plugin_dir = os.path.join(tmp_dir, "objects")
        os.makedirs(plugin_dir)

        device = torch.device("tpu")
        host_src = torch.zeros((num_blocks,) + per_block_shape, dtype=torch.float32)
        expected_block = torch.arange(128 * 2 * 2 * 128, dtype=torch.float32).reshape(
            per_block_shape
        )
        host_src[0] = expected_block
        tpu_src = host_src.to(device)
        # Materialize the copy in HBM before Raiden reads the buffers.
        synchronize_tensors(tpu_src)

        # Phase 1: save block 0 from TPU HBM through the dynamic storage plugin.
        writer_spec = _build_offload_spec(
            plugin_so=plugin_so,
            plugin_dir=plugin_dir,
            controller_port=portpicker.pick_unused_port(),
            job_name="plugin-writer",
            per_block_shape=per_block_shape,
            block_bytes=block_bytes,
        )
        # Shutdown callbacks run in reverse order: the manager, then the worker.
        with contextlib.ExitStack() as writer_shutdown:
            writer_worker = writer_spec.get_worker(
                _build_canonical_kv_caches(tpu_src, num_blocks)
            )
            writer_shutdown.callback(writer_worker.shutdown)
            writer_manager = writer_spec.get_manager()
            writer_shutdown.callback(writer_manager.shutdown)
            # KVCacheStore unblocks on RegisterWorker before the worker's
            # register_kv_backends() finishes loading the storage plugin.
            assert isinstance(writer_worker, rs.RaidenStoreOffloadingWorker)
            writer_worker._register_thread.join(timeout=30.0)
            assert not writer_worker._register_thread.is_alive()
            ctx = ReqContext(req_id="req-write")
            writer_manager.on_new_request(ctx)
            prepared = writer_manager.prepare_store([key], ctx)
            assert prepared is not None and prepared.keys_to_store == [key]
            writer_manager.submit_store_job(job_id=1, keys=[key], device_block_ids=[0])
            finished = writer_manager.drain_jobs({1})
            assert len(finished) == 1 and finished[0].success, finished
            writer_manager.on_request_finished(ctx)

        written_files = [
            name for name in os.listdir(plugin_dir) if name.endswith(".bin")
        ]
        assert written_files, "storage plugin wrote no block files"

        # Phase 2: fresh store and worker (empty host DRAM) reload from plugin.
        tpu_dst = torch.zeros(
            (num_blocks,) + per_block_shape, dtype=torch.float32, device=device
        )
        # torch_tpu defers a device zero-fill until first use. Flush it so the
        # buffer is in HBM before Raiden loads into it.
        synchronize_tensors(tpu_dst)
        reader_spec = _build_offload_spec(
            plugin_so=plugin_so,
            plugin_dir=plugin_dir,
            controller_port=portpicker.pick_unused_port(),
            job_name="plugin-reader",
            per_block_shape=per_block_shape,
            block_bytes=block_bytes,
        )
        # Shutdown callbacks run in reverse order: the manager, then the worker.
        with contextlib.ExitStack() as reader_shutdown:
            reader_worker = reader_spec.get_worker(
                _build_canonical_kv_caches(tpu_dst, num_blocks)
            )
            reader_shutdown.callback(reader_worker.shutdown)
            reader_manager = reader_spec.get_manager()
            reader_shutdown.callback(reader_manager.shutdown)
            # KVCacheStore unblocks on RegisterWorker before the worker's
            # register_kv_backends() finishes loading the storage plugin.
            assert isinstance(reader_worker, rs.RaidenStoreOffloadingWorker)
            reader_worker._register_thread.join(timeout=30.0)
            assert not reader_worker._register_thread.is_alive()
            ctx = ReqContext(req_id="req-read")
            reader_manager.on_new_request(ctx)
            assert reader_manager.lookup(key, ctx) == LookupResult.HIT
            load_spec = reader_manager.prepare_load([key], ctx)
            assert load_spec.key_sources[key] == ((CacheHitSource.DISK, 1),)
            reader_manager.submit_load_job(
                job_id=2,
                keys=[key],
                device_block_ids=[2],
                req_id="req-read",
                pinned=load_spec.pinned,
            )
            finished = reader_manager.drain_jobs({2})
            assert len(finished) == 1 and finished[0].success, finished
            reader_manager.on_request_finished(ctx)

        synchronize_device()
        actual_block = tpu_dst[2].detach().cpu()
        assert torch.equal(actual_block, expected_block)


def test_dynamic_storage_plugin_saves_and_reloads_block_on_tpu() -> None:
    """End-to-end TPU roundtrip through a dynamically loaded C ABI v1 plugin."""
    ok, detail = _can_allocate_tpu_tensor()
    if not ok:
        pytest.skip(f"real TPU tensor allocation is unavailable: {detail}")
    pytest.importorskip("tpu_sync.api.torch.kv_cache_manager")
    run_in_isolated_process(_run_plugin_save_and_reload_on_tpu, timeout=300)
