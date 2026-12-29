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

import importlib
import os
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_torchtpu.env_override import _TPU_VMEM_BYTES_PER_TENSOR_CORE


class TestTpuCompilerCache:
    @staticmethod
    def _config(*, max_num_seqs=16, num_gpu_blocks=1024):
        return SimpleNamespace(
            cache_config=SimpleNamespace(
                gpu_memory_utilization=0.9,
                num_gpu_blocks=num_gpu_blocks,
                num_gpu_blocks_override=None,
            ),
            model_config=SimpleNamespace(max_model_len=4096),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=2048,
                max_num_seqs=max_num_seqs,
            ),
            parallel_config=SimpleNamespace(data_parallel_size=1),
            speculative_config=None,
        )

    def test_tpu_hash_covers_derived_shapes(self):
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            base = compute_tpu_compilation_hash(self._config())
            different_batch = compute_tpu_compilation_hash(
                self._config(max_num_seqs=32)
            )
            different_kv = compute_tpu_compilation_hash(
                self._config(num_gpu_blocks=2048)
            )

        assert base != different_batch
        assert base != different_kv

    def test_tpu_hash_include_kv_false_ignores_kv_blocks(self):
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            base = compute_tpu_compilation_hash(
                self._config(num_gpu_blocks=1024), include_kv=False
            )
            different_kv = compute_tpu_compilation_hash(
                self._config(num_gpu_blocks=2048), include_kv=False
            )

        assert base == different_kv

    def test_tpu_hash_covers_plugin_compile_env(self):
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            with patch.dict(os.environ, {"ONEHOT_MOE_PERMUTE_THRESHOLD": "0"}):
                disabled = compute_tpu_compilation_hash(self._config())
            with patch.dict(os.environ, {"ONEHOT_MOE_PERMUTE_THRESHOLD": "4096"}):
                enabled = compute_tpu_compilation_hash(self._config())

        assert disabled != enabled

    def test_tpu_hash_ignores_the_phased_profiler_switch(self):
        """Selecting a profiler must not bust the compile cache: otherwise a
        profiled run recompiles everything, and so does the next plain one."""
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            with patch.dict(os.environ, {"USE_PHASED_PROFILER": "false"}):
                unprofiled = compute_tpu_compilation_hash(self._config())
            with patch.dict(os.environ, {"USE_PHASED_PROFILER": "true"}):
                phased = compute_tpu_compilation_hash(self._config())

        assert unprofiled == phased

    def test_tpu_hash_covers_native_compile_env(self):
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            with patch.dict(os.environ, {"XLA_FLAGS": "--xla_dump_to=/tmp/a"}):
                first = compute_tpu_compilation_hash(self._config())
            with patch.dict(os.environ, {"XLA_FLAGS": "--xla_dump_to=/tmp/b"}):
                second = compute_tpu_compilation_hash(self._config())

        assert first != second

    def test_tpu_hash_covers_compiler_versions(self):
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        versions = {
            "torch-tpu": "1",
            "jax": "1",
            "jaxlib": "1",
            "libtpu": "1",
        }
        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            with patch(
                "vllm_torchtpu.compilation.tpu_compiler.importlib_metadata.version",
                side_effect=versions.get,
            ):
                base = compute_tpu_compilation_hash(self._config())

            for package in versions:
                changed_versions = {**versions, package: "2"}
                with patch(
                    "vllm_torchtpu.compilation.tpu_compiler.importlib_metadata.version",
                    side_effect=changed_versions.get,
                ):
                    changed = compute_tpu_compilation_hash(self._config())
                assert base != changed

    @pytest.mark.parametrize(
        "libtpu_version",
        (pytest.param(None, id="no-package"), pytest.param("0.0.50", id="package")),
    )
    def test_tpu_hash_follows_custom_library_bytes_not_path(
        self, tmp_path, libtpu_version
    ):
        # JAX loads a custom TPU_LIBRARY_PATH in preference to the pip package,
        # so the hash follows that library's bytes whether or not libtpu is
        # installed, and not the path it was loaded from.
        from importlib import metadata as importlib_metadata

        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        def version(name):
            if name != "libtpu":
                return "1"
            if libtpu_version is None:
                raise importlib_metadata.PackageNotFoundError(name)
            return libtpu_version

        def compilation_hash(library):
            with (
                patch(
                    "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
                    return_value=[],
                ),
                patch(
                    "vllm_torchtpu.compilation.tpu_compiler.importlib_metadata.version",
                    side_effect=version,
                ),
                patch.dict(os.environ, {"TPU_LIBRARY_PATH": str(library)}),
            ):
                return compute_tpu_compilation_hash(self._config())

        build_a = b"build-a" * 4096
        # A different size as well as different bytes, so the cached
        # fingerprint of the first build at this path is not reused.
        build_b = b"build-b" * 8192
        library = tmp_path / "a" / "libtpu.so"
        library.parent.mkdir()
        library.write_bytes(build_a)
        hash_a = compilation_hash(library)
        library.write_bytes(build_b)
        hash_b = compilation_hash(library)
        assert hash_a != hash_b

        # The same build mounted at another path.
        moved = tmp_path / "b" / "libtpu.so"
        moved.parent.mkdir()
        moved.write_bytes(build_b)
        assert compilation_hash(moved) == hash_b

    def test_tpu_hash_covers_effective_data_parallel_size(self):
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            with patch.dict(os.environ, {"TORCH_TPU_DP_SIZE": "1"}):
                dp1 = compute_tpu_compilation_hash(self._config())
            with patch.dict(os.environ, {"TORCH_TPU_DP_SIZE": "4"}):
                dp4 = compute_tpu_compilation_hash(self._config())

        assert dp1 != dp4

    def test_runtime_hash_covers_custom_op_boundaries(self):
        from vllm_torchtpu.compilation import tpu_compiler

        source_root = Path(tpu_compiler.__file__).resolve().parents[2]
        hashed = {
            path.relative_to(source_root).as_posix()
            for path in tpu_compiler._iter_runtime_cache_key_files(source_root)
        }
        custom_op_boundaries = {
            path.relative_to(source_root).as_posix()
            for path in (source_root / "vllm_torchtpu").rglob("*.py")
            if re.search(r"\bjax_op\s*\(", path.read_text())
        }
        excluded_files = set(tpu_compiler._RUNTIME_CACHE_KEY_EXCLUDED_PATHS)
        excluded_dirs = tuple(
            f"{rel_path}/"
            for rel_path in tpu_compiler._RUNTIME_CACHE_KEY_EXCLUDED_PATHS
        )
        omni_only = {
            path
            for path in custom_op_boundaries
            if path in excluded_files or path.startswith(excluded_dirs)
        }
        assert custom_op_boundaries - omni_only <= hashed
        assert not {
            path
            for path in hashed
            if path in excluded_files or path.startswith(excluded_dirs)
        }
        assert {
            "vllm_torchtpu/distributed/pp_shift.py",
            "vllm_torchtpu/gdn_pool_layout.py",
            "vllm_torchtpu/kernels/quantized_matmul/blockwise_kernel.py",
            "vllm_torchtpu/kernels/pool_adapters.py",
            "vllm_torchtpu/kv_cache_spec_normalizer.py",
            "vllm_torchtpu/layers/adapter/fused_moe_decode.py",
            "vllm_torchtpu/models/minimax_m3/fp8_split.py",
            "vllm_torchtpu/models/vllm/kimi_k3/collective_ops.py",
            "vllm_torchtpu/models/vllm/kimi_k3/layers.py",
            "vllm_torchtpu/models/vllm/qwen3_next_patch.py",
        } <= hashed

    def test_runtime_hash_excluded_kernels_stay_omni_only(self):
        """Excluded diffusion kernels must have no caller in hashed code.

        An LLM path importing one would compile it into a cached executable
        whose key no longer covers the kernel's source.
        """
        from vllm_torchtpu.compilation import tpu_compiler

        source_root = Path(tpu_compiler.__file__).resolve().parents[2]
        excluded_files = set(tpu_compiler._RUNTIME_CACHE_KEY_EXCLUDED_PATHS)
        excluded_dirs = tuple(
            f"{rel_path}/"
            for rel_path in tpu_compiler._RUNTIME_CACHE_KEY_EXCLUDED_PATHS
        )
        importers = {
            path.relative_to(source_root).as_posix()
            for path in (source_root / "vllm_torchtpu").rglob("*.py")
            if not (
                path.relative_to(source_root).as_posix() in excluded_files
                or path.relative_to(source_root).as_posix().startswith(excluded_dirs)
            )
            and re.search(
                r"kernels\.diffusion_attention|kernels import diffusion_attention",
                path.read_text(),
            )
        }
        assert not importers

    def test_serving_only_kv_knobs_stay_out_of_the_compile_cache_key(self):
        """Serving-time knobs must stay out of the compile-cache key.

        Every `envs.py` entry not in `_TPU_COMPILE_ENV_IGNORED` is hashed, so
        a knob added there recompiles the world once on upgrade and again
        every time an operator retunes it.
        """
        from vllm_torchtpu.compilation.tpu_compiler import (
            _TPU_COMPILE_ENV_IGNORED,
            _tpu_compile_env_factors,
        )

        serving_only = {
            "TPU_IPC_SOCKET_DIR",
            "TPU_KV_CHANNEL_EXECUTOR_MAX_WORKERS",
            "TPU_KV_COORD_EXECUTOR_MAX_WORKERS",
            "TPU_KV_LATENCY_LOG_INTERVAL",
            "TPU_KV_PIN_SHM",
            "TPU_KV_RESHARD_TRANSPORT",
            "TPU_KV_SHM_POOL_GB",
            "TPU_KV_STAGE_WAITER_POOL_SIZE",
            "TPU_KV_STAGE_WAIT_TIMEOUT_SECS",
            "TPU_KV_TRANSFER_CHANNEL_NUMBER",
            "TPU_KV_TRANSFER_NAMESPACE",
            "TPU_KV_TRANSFER_PORT",
            "TPU_KV_WARMUP_ENABLED",
            "TPU_NODE_ID",
            "TPU_P2P_WAIT_PULL_TIMEOUT",
            "TPU_RAIDEN_ADVERTISE_HOST",
            "TPU_RAIDEN_FLUSH_REAL_REUSE",
            "TPU_RAIDEN_INLINE_LOAD",
            "TPU_RAIDEN_LOSS_TRACE",
            "TPU_RAIDEN_LRU_REFRESH",
            "TPU_RAIDEN_OFFLOAD_STATS",
            "TPU_RAIDEN_POOL_STAGING_LEASES",
            "TPU_RAIDEN_RESHARD_PORT_BASE",
            "TPU_RAIDEN_STAGE3_DEFERRED_SUBMIT",
            "TPU_RAIDEN_STAGE3_REGISTRATION_WAIT_S",
            "TPU_RAIDEN_STAGE3_SOCKETS_PER_PEER",
            "TPU_RAIDEN_STAGE3_STATUS_PROBE_S",
            "TPU_RAIDEN_STAGED_RESCUE",
            "TPU_RAIDEN_STAGED_RESCUE_SPLIT",
            "TPU_RAIDEN_STAGING_STORE_RESERVE",
            "TPU_RAIDEN_STORE_DISPATCH_PORT_BASE",
            "TPU_RAIDEN_TEST_REGISTRATION_DELAY_S",
            "TPU_RAIDEN_TRANSFER_NUM_SLOTS",
            "TPU_RAIDEN_WB_DROP_COVERED",
            "TPU_SIDE_CHANNEL_PORT",
            "TPU_USE_RAIDEN_CONNECTOR",
            "VLLM_TPU_CPU_PIN_EXCLUDE_CPUS",
            "DEBUG_TPU_LOCAL_RANK_OFFSET",
            "EXPERIMENTAL_RAIDEN_STORAGE_SKIP_PARALLELISM_CHECK",
            "RAIDEN_DISABLE_SINGLETON_WORKER",
            "RAIDEN_SHM_KEY",
            "RAIDEN_STORAGE_CAPACITY_GB",
            "RAIDEN_STORAGE_PATH",
            "RAIDEN_STORAGE_PROPERTIES",
            "RAIDEN_STORAGE_TYPE",
            "SPEC_WARMUP",
            "TORCH_TPU_BASE_PORT",
            "TORCH_TPU_MP_RENDEZVOUS_PORT",
            "TPU_LOCAL_RANK_OFFSET",
            "TPU_SHARDED_LOAD_SYNC_EVERY",
            "TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS",
            "VLLM_TORCHTPU_IPC_KEY",
            "VLLM_TPU_DEBUG_PCP_LAYOUT",
            "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_MIB",
            "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_RUNS",
            "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_STORE_MIB",
            "VLLM_TPU_OFFLOAD_SAVE_RETRIES",
            "VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH",
            "VLLM_TPU_OFFLOAD_WAIT_TIMEOUT_S",
            "VLLM_TPU_STEP_MIX_FILE",
            "VLLM_TPU_STEP_MIX_LOG",
            "VLLM_TPU_STEP_MIX_TAIL_TOKENS",
            "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES",
            "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT",
            "TPU_LIBRARY_PATH",
            "VLLM_TPU_SEGMENT_TOKENIZE",
            "VLLM_TPU_SEGMENT_TOKENIZE_CACHE_TOKENS",
            "VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS",
            "VLLM_TPU_DETOK_PRIME_SUFFIX",
        }

        assert serving_only <= _TPU_COMPILE_ENV_IGNORED
        assert not serving_only & set(_tpu_compile_env_factors())

    def test_tpu_hash_ignores_raiden_advertise_host_and_ports(self):
        """Per-pod Raiden advertise IPs and port bases must not bust the cache."""
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            with patch.dict(
                os.environ,
                {
                    "TPU_RAIDEN_ADVERTISE_HOST": "10.0.0.1",
                    "TPU_RAIDEN_RESHARD_PORT_BASE": "27000",
                    "TPU_RAIDEN_STORE_DISPATCH_PORT_BASE": "27100",
                },
            ):
                pod_a = compute_tpu_compilation_hash(self._config())
            with patch.dict(
                os.environ,
                {
                    "TPU_RAIDEN_ADVERTISE_HOST": "10.0.0.2",
                    "TPU_RAIDEN_RESHARD_PORT_BASE": "28000",
                    "TPU_RAIDEN_STORE_DISPATCH_PORT_BASE": "28100",
                },
            ):
                pod_b = compute_tpu_compilation_hash(self._config())

        assert pod_a == pod_b

    def test_every_registry_entry_is_hashed_or_deliberately_ignored(self):
        """The two sets must partition the registry, so a new entry forces a
        deliberate hash-or-ignore choice, and a stale exemption cannot sit
        waiting for a later knob to reuse its name."""
        from vllm_torchtpu import envs
        from vllm_torchtpu.compilation.tpu_compiler import (
            _TPU_COMPILE_ENV_IGNORED,
            _tpu_compile_env_factors,
        )

        registry = set(envs.environment_variables)
        stale = _TPU_COMPILE_ENV_IGNORED - registry
        assert not stale, f"ignored but no longer in envs.py: {sorted(stale)}"
        assert set(_tpu_compile_env_factors()) | _TPU_COMPILE_ENV_IGNORED == registry

    def test_aot_hash_includes_tpu_compiler_hash(self):
        from vllm.compilation import caching

        from vllm_torchtpu import _patch_vllm_aot_compile_cache_key

        def upstream_factors(_):
            return ["upstream"]

        with patch.object(caching, "aot_compile_hash_factors", upstream_factors):
            _patch_vllm_aot_compile_cache_key()
            with patch(
                "vllm_torchtpu.compilation.tpu_compiler.compute_tpu_compilation_hash",
                return_value="tpu",
            ):
                factors = caching.aot_compile_hash_factors(self._config())

        assert factors == ["upstream", "tpu"]

    def test_env_override_mapping(self):
        """Verify that setting TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT sets
        TORCH_TPU_TIER2_COMPILATION_CACHE default.
        """
        env_mock = {
            "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": "/tmp/test_tier3_cache_env",
        }
        with patch.dict(os.environ, env_mock, clear=True):
            # Reload env_override to re-execute its top-level statements
            import vllm_torchtpu.env_override

            importlib.reload(vllm_torchtpu.env_override)

            assert (
                os.environ.get("TORCH_TPU_TIER2_COMPILATION_CACHE") == "tpu_tier2_cache"
            )

    @staticmethod
    def _sc_offload_flags() -> list[str]:
        return [
            token
            for token in os.environ.get("LIBTPU_INIT_ARGS", "").split()
            if "offload_min_size_in_bytes" in token
        ]

    @pytest.mark.parametrize(
        "value,expected_threshold",
        [
            ("12345", 12345),
            ("auto", _TPU_VMEM_BYTES_PER_TENSOR_CORE["v6e"]),
            ("", _TPU_VMEM_BYTES_PER_TENSOR_CORE["v6e"]),
            ("0", None),
        ],
    )
    def test_env_override_sc_offload_threshold(self, value, expected_threshold):
        """An explicit value is used as given, unset/empty/auto resolves
        from the chip family, and 0 sets no flag at all."""
        env_mock = {
            "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES": value,
            "TPU_ACCELERATOR_TYPE": "v6e-8",
        }
        with patch.dict(os.environ, env_mock, clear=True):
            import vllm_torchtpu.env_override

            importlib.reload(vllm_torchtpu.env_override)

            expected = (
                []
                if expected_threshold is None
                else [
                    f"--xla_tpu_sparse_core_{op}_offload_min_size_in_bytes="
                    f"{expected_threshold}"
                    for op in ("all_reduce", "all_gather")
                ]
            )
            assert self._sc_offload_flags() == expected

    @pytest.mark.parametrize("value", ["banana", "-1"])
    def test_env_override_sc_offload_bad_value_raises(self, value):
        """A value that is not "auto" or a non-negative integer stops the
        package import with an error that names the variable, rather than
        silently running without the SC-offload flag."""
        env_mock = {
            "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES": value,
            "TPU_ACCELERATOR_TYPE": "v6e-8",
        }
        with patch.dict(os.environ, env_mock, clear=True):
            import vllm_torchtpu.env_override

            with pytest.raises(
                ValueError, match="SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES"
            ):
                importlib.reload(vllm_torchtpu.env_override)

    def test_experimental_libtpu_init_args_lists_the_flags_libtpu_will_read(self):
        """The user's flags, env_override's defaults, and flags set later."""
        env_mock = {
            "LIBTPU_INIT_ARGS": "--xla_user_flag=1 --tpu_user_flag",
            "TPU_ACCELERATOR_TYPE": "v6e-8",
        }
        with patch.dict(os.environ, env_mock, clear=True):
            import vllm_torchtpu.env_override

            importlib.reload(vllm_torchtpu.env_override)
            vllm_torchtpu.env_override.set_libtpu_flag_default("--xla_later", "2")

            args = vllm_torchtpu.env_override.experimental_libtpu_init_args()
            assert {
                "--xla_user_flag=1",
                "--tpu_user_flag",
                "--xla_tpu_use_dynamic_smem_negotiation=true",
                "--xla_later=2",
            } <= set(args)
            assert args == os.environ["LIBTPU_INIT_ARGS"].split()

    def test_envs_module_imports_only_the_standard_library(self):
        """env_override.py imports envs while the package's own __init__ is
        still running, which is only safe while envs.py depends on nothing
        in this package."""
        import ast
        import sys

        import vllm_torchtpu.envs

        tree = ast.parse(Path(vllm_torchtpu.envs.__file__).read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or "").split(".")[0])
        assert imported <= sys.stdlib_module_names, (
            f"envs.py imports non-stdlib modules: "
            f"{sorted(imported - sys.stdlib_module_names)}"
        )

    def test_env_override_disables_breakable_cudagraph(self):
        """Verify that the TPU plugin always disables breakable cudagraph."""
        with patch.dict(os.environ, {"VLLM_USE_BREAKABLE_CUDAGRAPH": "1"}):
            import vllm_torchtpu.env_override

            importlib.reload(vllm_torchtpu.env_override)

            assert os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] == "0"

    def test_env_override_no_clobber(self):
        """Verify that existing native variables are not overwritten by env_override."""
        env_mock = {
            "VLLM_XLA_CACHE_PATH": "/tmp/test_xla_cache_env",
            "TORCH_TPU_INTERNAL_TIER3_COMPILATION_CACHE_ROOT": "/custom/tier3/path",
            "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": "/custom/tier3/path",
            "TORCH_TPU_INTERNAL_TIER2_COMPILATION_CACHE": "custom_tier2",
            "TORCH_TPU_TIER2_COMPILATION_CACHE": "custom_tier2",
        }
        with patch.dict(os.environ, env_mock, clear=True):
            import vllm_torchtpu.env_override

            importlib.reload(vllm_torchtpu.env_override)

            assert (
                os.environ.get("TORCH_TPU_INTERNAL_TIER3_COMPILATION_CACHE_ROOT")
                == "/custom/tier3/path"
            )
            assert (
                os.environ.get("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT")
                == "/custom/tier3/path"
            )

            assert (
                os.environ.get("TORCH_TPU_INTERNAL_TIER2_COMPILATION_CACHE")
                == "custom_tier2"
            )
            assert os.environ.get("TORCH_TPU_TIER2_COMPILATION_CACHE") == "custom_tier2"

    def test_tpu_compilation_handle_serialization(self):
        """Round-trip the artifact payload TpuCompilerAdaptor.compile writes."""
        import pickle

        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilationHandle

        handle = TpuCompilationHandle(
            key="test_key_123",
            entry="mock_entry",
            signature=(("torch.int32", (16,)),),
            was_wrapped=True,
        )
        loaded = pickle.loads(pickle.dumps(handle))
        assert isinstance(loaded, TpuCompilationHandle)
        assert loaded.key == "test_key_123"
        assert loaded.entry == "mock_entry"
        assert loaded.signature == (("torch.int32", (16,)),)
        assert loaded.was_wrapped is True

    def test_replay_refuses_artifacts_it_cannot_vouch_for(self, tmp_path):
        """Stale or damaged artifacts recompile instead of being replayed.

        The older format stored a bare executable picked off a shared list by
        index, with nothing tying it to the graph it was saved under, so
        replaying one can run the wrong program. Restoring such a pickle leaves
        `entry` at its class default of None, and it is refused on that basis.
        """
        import pickle

        from vllm_torchtpu.compilation.tpu_compiler import (
            TpuCompilationHandle,
            TpuCompilerAdaptor,
        )

        compiler = TpuCompilerAdaptor()
        path = tmp_path / "artifact"

        legacy = object.__new__(TpuCompilationHandle)
        legacy.__dict__.update(key="k", executable="mock_exe")
        assert legacy.entry is None
        path.write_bytes(pickle.dumps(legacy))
        assert compiler._replay(str(path), graph=None, was_wrapped=False) is None

        path.write_bytes(pickle.dumps({"key": "k", "executable": "mock_exe"}))
        assert compiler._replay(str(path), graph=None, was_wrapped=False) is None

        path.write_bytes(b"not a pickle")
        assert compiler._replay(str(path), graph=None, was_wrapped=False) is None

        assert (
            compiler._replay(str(tmp_path / "missing"), graph=None, was_wrapped=False)
            is None
        )

    def test_compiler_initialize_cache(self):
        """Verify that TpuCompilerAdaptor sets cache_dir accurately."""
        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        compiler = TpuCompilerAdaptor()
        compiler.initialize_cache(cache_dir="/tmp/test_cache_dir")
        assert compiler.cache_dir == "/tmp/test_cache_dir"

    def test_runtime_hash_excludes_omni_rope(self):
        """Verify that diffusion/Omni specific paths are excluded from the hash."""
        from vllm_torchtpu.compilation.tpu_compiler import (
            _RUNTIME_CACHE_KEY_EXCLUDED_PATHS,
        )

        assert (
            "vllm_torchtpu/kernels/diffusion_attention"
            in _RUNTIME_CACHE_KEY_EXCLUDED_PATHS
        )
        assert "vllm_torchtpu/omni/rope.py" in _RUNTIME_CACHE_KEY_EXCLUDED_PATHS

    def test_run_backend_restarts_scheduling_group_ids(self, monkeypatch):
        """A bucket's HLO, and so its cache key, must not depend on what the
        rank compiled before it."""
        from vllm_torchtpu.compilation import tpu_compiler
        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor
        from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import config

        firsts = []

        def fake_backend(graph, example_inputs):
            firsts.append(config.reserve_scheduling_group_ids(3))
            return lambda *args: args

        monkeypatch.setattr(tpu_compiler, "_tpu_backend", fake_backend)
        compiler = TpuCompilerAdaptor()
        compiler._run_backend(None, [])
        compiler._run_backend(None, [])
        assert firsts == [1, 1]

    def test_run_backend_compiles_under_the_bucket_xla_options(self, monkeypatch):
        """TPU_XLA_DEDUP_MIN_BUNDLES reaches the compile of the buckets it
        names, and only those."""
        import contextlib

        from vllm_torchtpu.compilation import tpu_compiler
        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        active = []
        seen = []

        @contextlib.contextmanager
        def fake_options(options):
            active.append(options)
            try:
                yield
            finally:
                active.pop()

        def fake_backend(graph, example_inputs):
            seen.append(dict(active[-1]) if active else None)
            return lambda *args: args

        monkeypatch.setenv("TPU_XLA_DEDUP_MIN_BUNDLES", "16:512;32-64:1024")
        monkeypatch.setattr(tpu_compiler, "custom_compiler_options", fake_options)
        monkeypatch.setattr(tpu_compiler, "_tpu_backend", fake_backend)
        compiler = TpuCompilerAdaptor()
        for size in (16, 48, 96, None):
            compiler._run_backend(None, [], size)
        key = "xla_tpu_deduplicated_hlo_min_bundle_count"
        assert seen == [{key: "512"}, {key: "1024"}, None, None]

    @pytest.mark.parametrize(
        "spec", ["16=512", "64-32:1024", "16:512;", "a:1", "16-64:512;32:1024"]
    )
    def test_xla_options_reject_a_malformed_spec(self, monkeypatch, spec):
        from vllm_torchtpu.compilation.tpu_compiler import xla_compile_options

        monkeypatch.setenv("TPU_XLA_DEDUP_MIN_BUNDLES", spec)
        with pytest.raises(ValueError, match="TPU_XLA_DEDUP_MIN_BUNDLES"):
            xla_compile_options(16)

    def test_xla_options_merge_bucket_options(self, monkeypatch):
        """TPU_XLA_BUCKET_OPTIONS adds its options to the buckets it names,
        beside TPU_XLA_DEDUP_MIN_BUNDLES's threshold."""
        from vllm_torchtpu.compilation.tpu_compiler import xla_compile_options

        monkeypatch.setenv("TPU_XLA_DEDUP_MIN_BUNDLES", "16:512;32-64:1024")
        monkeypatch.setenv(
            "TPU_XLA_BUCKET_OPTIONS", "48-96:xla_a=true+xla_b=-1;512:xla_c=0"
        )
        key = "xla_tpu_deduplicated_hlo_min_bundle_count"
        assert xla_compile_options(16) == {key: "512"}
        assert xla_compile_options(48) == {key: "1024", "xla_a": "true", "xla_b": "-1"}
        assert xla_compile_options(96) == {"xla_a": "true", "xla_b": "-1"}
        assert xla_compile_options(512) == {"xla_c": "0"}
        assert xla_compile_options(256) == {}
        assert xla_compile_options(None) == {}

    @pytest.mark.parametrize(
        "spec",
        [
            "16:xla_a",
            "16:xla_a=1,xla_b=2",
            "16:xla_a=1+",
            "16-64:xla_a=1;32:xla_b=1",
            "16:xla_tpu_deduplicated_hlo_min_bundle_count=64",
            "16:xla_a=1+xla_a=2",
        ],
    )
    def test_xla_bucket_options_reject_a_malformed_spec(self, monkeypatch, spec):
        from vllm_torchtpu.compilation.tpu_compiler import xla_compile_options

        monkeypatch.setenv("TPU_XLA_DEDUP_MIN_BUNDLES", "16:512")
        monkeypatch.setenv("TPU_XLA_BUCKET_OPTIONS", spec)
        with pytest.raises(ValueError, match="TPU_XLA_BUCKET_OPTIONS"):
            xla_compile_options(16)

    @staticmethod
    def _peer_compilers(tmp_path, monkeypatch, n=2, peer_replay="1"):
        """Compilers for local ranks 0..n-1 of one host, with a fake backend
        that records which ranks really compiled. peer_replay=None leaves
        TPU_PRECOMPILE_PEER_REPLAY unset."""
        import torch
        from vllm.config.utils import Range

        from vllm_torchtpu.compilation import tpu_compiler
        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        if peer_replay is None:
            monkeypatch.delenv("TPU_PRECOMPILE_PEER_REPLAY", raising=False)
        else:
            monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", peer_replay)
        compiled, replayed = [], []

        class Compiled:
            def __init__(self, rank):
                self.rank = rank

            def __call__(self, *args):
                return (self.rank,)

            def serialize(self):
                return f"entry-from-rank-{self.rank}"

        def compilers():
            for rank in range(n):
                compiler = TpuCompilerAdaptor()
                compiler.initialize_cache(
                    cache_dir=str(tmp_path / "hash" / f"rank_{rank}_0" / "backbone")
                )
                compiler.rank = rank
                yield compiler

        current = {}

        def fake_backend(graph, example_inputs):
            compiled.append(current["rank"])
            return Compiled(current["rank"])

        def fake_deserialize(entry):
            replayed.append(entry)
            return lambda *args: (entry,)

        monkeypatch.setattr(tpu_compiler, "_tpu_backend", fake_backend)
        monkeypatch.setattr(tpu_compiler, "_deserialize_entry", fake_deserialize)
        monkeypatch.setattr(tpu_compiler, "_PEER_POLL_S", 0.01)

        def compile(compiler, graph=None):
            current["rank"] = compiler.rank
            if graph is None:
                graph = torch.fx.symbolic_trace(lambda x: x * 2 + 1)
            return compiler.compile(
                graph, [], {}, Range(start=1, end=4096), key="artifact_bucket"
            )

        return list(compilers()), compile, compiled, replayed

    def test_a_peer_artifact_is_replayed_instead_of_compiled(
        self, tmp_path, monkeypatch
    ):
        """The second rank of a host replays what the first one saved, and its
        own cache entry is the same file, not a copy."""
        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        compile(a)
        fn, handle = compile(b)

        assert compiled == [0]
        # Rank 0 reloads its own saved artifact; rank 1 replays it from rank 0.
        assert replayed == ["entry-from-rank-0", "entry-from-rank-0"]
        assert fn() == "entry-from-rank-0"
        key, path, _ = handle
        assert path == os.path.join(b.cache_dir, key)
        assert os.path.samefile(path, os.path.join(a.cache_dir, key))
        assert sorted(os.listdir(tmp_path / "hash")) == ["rank_0_0", "rank_1_0"]
        assert os.listdir(b.cache_dir) == [key]

    def test_a_peer_artifact_of_another_graph_is_not_replayed(
        self, tmp_path, monkeypatch
    ):
        """vLLM's key names a bucket, not a graph: a rank that traced
        something else, e.g. with its rank baked in, compiles its own."""
        import torch

        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        compile(a, torch.fx.symbolic_trace(lambda x: x * 2 + 1))
        compile(b, torch.fx.symbolic_trace(lambda x: x * 2 + 2))

        assert compiled == [0, 1]
        # Each compiling rank also reloads the artifact it saved.
        assert replayed == ["entry-from-rank-0", "entry-from-rank-1"]
        assert not os.path.samefile(
            os.path.join(a.cache_dir, "artifact_bucket"),
            os.path.join(b.cache_dir, "artifact_bucket"),
        )

    def test_a_rank_waits_for_the_peer_that_compiles_a_bucket(
        self, tmp_path, monkeypatch
    ):
        import threading

        from vllm_torchtpu.compilation.tpu_compiler import wait_for_peer_artifact

        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        result = {}

        def waiter():
            with wait_for_peer_artifact(30.0):
                result["fn"], _ = compile(b)

        thread = threading.Thread(target=waiter)
        thread.start()
        thread.join(0.2)
        assert thread.is_alive()
        compile(a)
        thread.join(30.0)

        assert not thread.is_alive()
        assert compiled == [0]
        assert result["fn"]() == "entry-from-rank-0"

    def test_a_rank_compiles_itself_when_no_peer_saves_in_time(
        self, tmp_path, monkeypatch
    ):
        from vllm_torchtpu.compilation.tpu_compiler import wait_for_peer_artifact

        (_, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        with wait_for_peer_artifact(0.05):
            compile(b)
        assert compiled == [1]
        assert replayed == ["entry-from-rank-1"]

    def test_compile_reloads_saved_artifact_and_releases_in_process_result(
        self, tmp_path, monkeypatch
    ):
        """A compiling rank replaces its in-process result with a replay of
        the saved artifact so cold and warm boots hold identical HBM."""
        import weakref

        from vllm_torchtpu.compilation import tpu_compiler

        (a,), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, n=1, peer_replay="0"
        )
        built = []
        real_backend = tpu_compiler._tpu_backend

        def backend(graph, example_inputs):
            result = real_backend(graph, example_inputs)
            built.append(weakref.ref(result))
            return result

        monkeypatch.setattr(tpu_compiler, "_tpu_backend", backend)
        fn, handle = compile(a)

        assert compiled == [0]
        assert replayed == ["entry-from-rank-0"]
        assert fn() == "entry-from-rank-0"
        assert handle is not None
        assert built[0]() is None

    def test_load_self_heal_reloads_saved_artifact(self, tmp_path, monkeypatch):
        """Self-heal recompiles inside `load()` also reload from disk and drop
        the in-process compile result."""
        import weakref

        import torch
        from vllm.config.compilation import Range

        from vllm_torchtpu.compilation import tpu_compiler

        (a,), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, n=1, peer_replay="0"
        )
        _, handle = compile(a)
        assert handle is not None
        _, path, _ = handle
        with open(path, "wb") as f:
            f.write(b"corrupt")

        built = []
        real_backend = tpu_compiler._tpu_backend

        def backend(graph, example_inputs):
            result = real_backend(graph, example_inputs)
            built.append(weakref.ref(result))
            return result

        monkeypatch.setattr(tpu_compiler, "_tpu_backend", backend)
        fn = a.load(
            handle,
            torch.fx.symbolic_trace(lambda x: x * 2 + 1),
            [],
            0,
            Range(start=1, end=4096),
        )

        assert compiled == [0, 0]
        assert fn() == "entry-from-rank-0"
        assert replayed[-1] == "entry-from-rank-0"
        assert built[0]() is None

    def test_the_in_process_result_is_kept_when_the_reload_fails(
        self, tmp_path, monkeypatch
    ):
        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        (a,), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, n=1, peer_replay="0"
        )
        monkeypatch.setattr(TpuCompilerAdaptor, "_replay", lambda *args, **kw: None)
        fn, handle = compile(a)

        assert compiled == [0]
        assert replayed == []
        assert fn() == 0
        assert handle is not None

    def test_nothing_is_reloaded_without_a_saved_artifact(self, tmp_path, monkeypatch):
        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        (a,), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, n=1, peer_replay="0"
        )
        monkeypatch.setattr(TpuCompilerAdaptor, "_save_handle", lambda *a, **k: False)
        fn, handle = compile(a)

        assert compiled == [0]
        assert replayed == []
        assert fn() == 0
        assert handle is None

    def test_a_rank_stops_waiting_when_the_owner_cannot_save(
        self, tmp_path, monkeypatch
    ):
        """An owner with nothing to save leaves a marker; its waiter compiles
        the bucket at once instead of waiting out the full timeout."""
        import time

        from vllm_torchtpu.compilation import tpu_compiler
        from vllm_torchtpu.compilation.tpu_compiler import wait_for_peer_artifact

        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        backend = tpu_compiler._tpu_backend
        # No serialize(): nothing the owner can hand over.
        monkeypatch.setattr(
            tpu_compiler,
            "_tpu_backend",
            lambda graph, inputs: (lambda *args: backend(graph, inputs)(*args)),
        )
        compile(a)
        assert os.path.exists(os.path.join(a.cache_dir, "artifact_bucket.failed"))
        start = time.monotonic()
        with wait_for_peer_artifact(30.0):
            fn, _ = compile(b)
        assert time.monotonic() - start < 10.0
        assert replayed == []
        # The lazy backend compiles on the first call: b built its own.
        fn()
        assert compiled == [1]

    def test_a_rank_stops_waiting_when_the_owner_save_fails(
        self, tmp_path, monkeypatch
    ):
        """An owner whose save fails (e.g. a full disk) leaves a marker; its
        waiter compiles the bucket at once instead of waiting out the timeout."""
        import time

        from vllm_torchtpu.compilation.tpu_compiler import (
            TpuCompilerAdaptor,
            wait_for_peer_artifact,
        )

        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        monkeypatch.setattr(
            TpuCompilerAdaptor, "_save_handle", lambda self, *args: False
        )
        _, handle = compile(a)
        assert handle is None
        assert os.path.exists(os.path.join(a.cache_dir, "artifact_bucket.failed"))
        start = time.monotonic()
        with wait_for_peer_artifact(30.0):
            compile(b)
        assert time.monotonic() - start < 10.0
        assert compiled == [0, 1]
        assert replayed == []

    def test_a_marker_for_another_graph_is_ignored(self, tmp_path, monkeypatch):
        """A marker from a rank that traced a different graph does not cut the
        wait short: the rank compiling this graph may still save it."""
        import time

        import torch

        from vllm_torchtpu.compilation.tpu_compiler import (
            TpuCompilerAdaptor,
            wait_for_peer_artifact,
        )

        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        monkeypatch.setattr(
            TpuCompilerAdaptor, "_save_handle", lambda self, *args: False
        )
        compile(a, graph=torch.fx.symbolic_trace(lambda x: x * 3 - 1))
        assert os.path.exists(os.path.join(a.cache_dir, "artifact_bucket.failed"))
        start = time.monotonic()
        with wait_for_peer_artifact(0.3):
            compile(b)
        assert time.monotonic() - start >= 0.3
        assert compiled == [0, 1]

    def test_a_marker_from_an_earlier_run_is_ignored(self, tmp_path, monkeypatch):
        """A marker older than this process does not cut the wait short."""
        import time

        from vllm_torchtpu.compilation import tpu_compiler
        from vllm_torchtpu.compilation.tpu_compiler import wait_for_peer_artifact

        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        os.makedirs(a.cache_dir)
        marker = os.path.join(a.cache_dir, "artifact_bucket.failed")
        open(marker, "w").close()
        old = tpu_compiler._PROCESS_START - 3600
        os.utime(marker, (old, old))
        start = time.monotonic()
        with wait_for_peer_artifact(0.3):
            compile(b)
        assert time.monotonic() - start >= 0.3
        assert compiled == [1]

    def test_a_saved_artifact_clears_an_old_marker(self, tmp_path, monkeypatch):
        (a, _), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        os.makedirs(a.cache_dir)
        marker = os.path.join(a.cache_dir, "artifact_bucket.failed")
        open(marker, "w").close()
        compile(a)
        assert not os.path.exists(marker)
        assert os.path.exists(os.path.join(a.cache_dir, "artifact_bucket"))

    def test_no_peer_replay_outside_a_rank_cache_dir(self, tmp_path, monkeypatch):
        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        a.initialize_cache(cache_dir=str(tmp_path / "x" / "backbone"))
        b.initialize_cache(cache_dir=str(tmp_path / "y" / "backbone"))
        compile(a)
        compile(b)
        assert compiled == [0, 1]

    @pytest.mark.parametrize("peer_replay", ["0", None])
    def test_peer_replay_off_compiles_every_rank_itself(
        self, tmp_path, monkeypatch, peer_replay
    ):
        """TPU_PRECOMPILE_PEER_REPLAY off, explicitly or by default (None): no
        peer lookup, no wait, no link, and no fingerprint recorded; each rank
        compiles and saves its own."""
        import pickle

        from vllm_torchtpu.compilation import tpu_compiler
        from vllm_torchtpu.compilation.tpu_compiler import (
            TpuCompilerAdaptor,
            wait_for_peer_artifact,
        )

        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch, peer_replay=peer_replay
        )

        def no_peer_lookup(*args, **kwargs):
            raise AssertionError("looked for a peer artifact")

        monkeypatch.setattr(TpuCompilerAdaptor, "_peer_paths", no_peer_lookup)
        monkeypatch.setattr(TpuCompilerAdaptor, "_link_artifact", no_peer_lookup)
        monkeypatch.setattr(tpu_compiler, "_graph_fingerprint", no_peer_lookup)

        compile(a)
        with wait_for_peer_artifact(30.0):
            _, handle = compile(b)

        assert compiled == [0, 1]
        # Each compiling rank reloads the artifact it saved.
        assert replayed == ["entry-from-rank-0", "entry-from-rank-1"]
        key, path, _ = handle
        assert not os.path.samefile(path, os.path.join(a.cache_dir, key))
        with open(path, "rb") as f:
            assert pickle.load(f).fingerprint is None


def test_deserialize_entry_does_not_copy_the_entry():
    """Replay rebuilds the runnable from the entry itself: a deepcopy would load
    a second TPU executable."""
    from vllm_torchtpu.compilation.tpu_compiler import _deserialize_entry

    class Entry:
        def __init__(self):
            self.guards_expr = "guards"
            self.sanitized_aot_config = object()

        def wrap_post_compile(self, example_inputs, aot_config, options):
            return lambda boxed_args: sum(boxed_args)

        def __deepcopy__(self, memo):
            raise AssertionError("replay must not deepcopy the entry")

    assert _deserialize_entry(Entry())(2, 3, 7) == 12


def test_save_and_replay_evict_artifact_page_cache(tmp_path, monkeypatch):
    import torch.fx as fx

    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import tpu_compiler

    events: list[tuple[str, int, int, int, int]] = []

    def fake_fdatasync(fd: int) -> None:
        events.append(("fdatasync", fd, 0, 0, 0))

    def fake_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
        events.append(("fadvise", fd, offset, length, advice))

    monkeypatch.setattr(os, "fdatasync", fake_fdatasync, raising=False)
    monkeypatch.setattr(os, "posix_fadvise", fake_fadvise, raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    monkeypatch.setattr(
        tpu_compiler, "_deserialize_entry", lambda entry: lambda *args: entry
    )

    graph = fx.GraphModule({}, fx.Graph())
    adaptor = object.__new__(tpu_compiler.TpuCompilerAdaptor)
    path = str(tmp_path / "artifact_test")

    # With peer replay off, save fdatasyncs before DONTNEED, and replay evicts.
    monkeypatch.setattr(envs, "TPU_PRECOMPILE_PEER_REPLAY", False)
    assert adaptor._save_handle("k", path, "entry-1", graph, False, None) is True
    assert len(events) == 2
    assert events[0][0] == "fdatasync"
    assert events[1][0] == "fadvise"
    assert events[0][1] == events[1][1]
    assert events[1][2:] == (0, 0, 4)

    events.clear()
    replayed = adaptor._replay(path, graph, False)
    assert replayed is not None
    assert len(events) == 1
    assert events[0][0] == "fadvise"
    assert events[0][2:] == (0, 0, 4)

    # With peer replay on, save, owner reload, and peer replay keep pages hot
    # so sibling ranks hit page cache; warm load (_replay default) still evicts.
    events.clear()
    monkeypatch.setattr(envs, "TPU_PRECOMPILE_PEER_REPLAY", True)
    monkeypatch.setattr(
        adaptor,
        "_run_backend",
        lambda g, inp, size=None: (lambda *a: "live", "entry-2"),
    )
    fn, saved, had_entry = adaptor._compile_and_save(
        key="k",
        save_path=path,
        graph=graph,
        example_inputs=[],
        was_wrapped=False,
        fingerprint="fp",
        reload_after_save=True,
    )
    assert saved is True
    assert had_entry is True
    assert fn() == "entry-2"
    assert events == []

    monkeypatch.setattr(adaptor, "_peer_paths", lambda key: [path])
    peer_res = adaptor._replay_from_peer("k", graph, False, "fp")
    assert peer_res is not None
    assert events == []

    assert adaptor._replay(path, graph, False, fingerprint="fp") is not None
    assert len(events) == 1
    assert events[0][0] == "fadvise"
    assert events[0][2:] == (0, 0, 4)
