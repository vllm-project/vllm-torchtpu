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

    def test_tpu_hash_covers_the_one_core_moe_prefill_flags(self):
        """FUSED_MOE_PREFILL_NVFP4_ONE_CORE swaps the routed-expert kernel at
        the gated buckets, and its MIN_TOKENS moves the gate: both change the
        compiled programs, so both must change the key."""
        from vllm_torchtpu.compilation.tpu_compiler import (
            _TPU_COMPILE_ENV_IGNORED,
            compute_tpu_compilation_hash,
        )

        names = {
            "FUSED_MOE_PREFILL_NVFP4_ONE_CORE",
            "FUSED_MOE_PREFILL_NVFP4_ONE_CORE_MIN_TOKENS",
        }
        assert not names & _TPU_COMPILE_ENV_IGNORED
        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            with patch.dict(os.environ, {"FUSED_MOE_PREFILL_NVFP4_ONE_CORE": "0"}):
                off = compute_tpu_compilation_hash(self._config())
            with patch.dict(os.environ, {"FUSED_MOE_PREFILL_NVFP4_ONE_CORE": "1"}):
                on = compute_tpu_compilation_hash(self._config())
            with patch.dict(
                os.environ,
                {
                    "FUSED_MOE_PREFILL_NVFP4_ONE_CORE": "1",
                    "FUSED_MOE_PREFILL_NVFP4_ONE_CORE_MIN_TOKENS": "1024",
                },
            ):
                on_1024 = compute_tpu_compilation_hash(self._config())

        assert len({off, on, on_1024}) == 3

    def test_runtime_hash_covers_the_one_core_moe_prefill_op(self):
        """layers/adapter is listed file by file, so the op's module needs its
        own entry: its body picks the kernel by token count."""
        from vllm_torchtpu.compilation import tpu_compiler

        source_root = Path(tpu_compiler.__file__).resolve().parents[2]
        hashed = {
            path.relative_to(source_root).as_posix()
            for path in tpu_compiler._iter_runtime_cache_key_files(source_root)
        }
        assert "vllm_torchtpu/layers/adapter/moe_prefill_one_core.py" in hashed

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

    def test_tpu_hash_ignores_the_raiden_advertise_host(self):
        """The advertised host is the pod address: hashing it gives every pod its
        own compile cache, so a cache restored from an earlier pod misses."""
        from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            with patch.dict(os.environ, {"TPU_RAIDEN_ADVERTISE_HOST": "10.0.0.1"}):
                first_pod = compute_tpu_compilation_hash(self._config())
            with patch.dict(os.environ, {"TPU_RAIDEN_ADVERTISE_HOST": "10.0.0.2"}):
                second_pod = compute_tpu_compilation_hash(self._config())

        assert first_pod == second_pod

    def test_tpu_hash_ignores_the_pipeline_extra_steps(self):
        """The steps a pipeline engine keeps in flight size host-side queues
        and message rings only: unset, 2 and 4 share one compile cache, and
        the key is the one a tree without the knob computes."""
        from vllm_torchtpu.compilation.tpu_compiler import (
            _tpu_compile_env_factors,
            compute_tpu_compilation_hash,
        )

        key = "TPU_PP_BUFFERED_EXTRA_STEPS"
        hashes = []
        with patch(
            "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
            return_value=[],
        ):
            for value in (None, "2", "4"):
                with patch.dict(os.environ):
                    os.environ.pop(key, None)
                    if value is not None:
                        os.environ[key] = value
                    hashes.append(compute_tpu_compilation_hash(self._config()))
                    assert key not in _tpu_compile_env_factors()

        assert len(set(hashes)) == 1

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
            if any(
                builder in path.read_text()
                for builder in (
                    "pallas.jax_op",
                    "sharded_jax_op(",
                    "pcp_streaming_jax_op(",
                )
            )
        }
        assert custom_op_boundaries <= hashed
        assert {
            "vllm_torchtpu/kernels/quantized_matmul/blockwise_kernel.py",
            "vllm_torchtpu/kernels/pool_adapters.py",
            "vllm_torchtpu/models/vllm/kimi_k3/collective_ops.py",
            "vllm_torchtpu/models/vllm/kimi_k3/layers.py",
        } <= hashed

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
            "TPU_KV_SHM_POOL_GB",
            "TPU_KV_STAGE_WAITER_POOL_SIZE",
            "TPU_KV_STAGE_WAIT_TIMEOUT_SECS",
            "TPU_KV_TRANSFER_CHANNEL_NUMBER",
            "TPU_KV_TRANSFER_NAMESPACE",
            "TPU_KV_TRANSFER_PORT",
            "TPU_KV_WARMUP_ENABLED",
            "TPU_NODE_ID",
            "TPU_P2P_WAIT_PULL_TIMEOUT",
            "TPU_RAIDEN_GLM_FINGERPRINT_PEER_VERSIONS",
            "TPU_RAIDEN_INLINE_LOAD",
            "TPU_RAIDEN_POOL_STAGING_LEASES",
            "TPU_RAIDEN_FULL_MIRROR_TAGS",
            "TPU_RAIDEN_STAGE3_DEFERRED_SUBMIT",
            "TPU_RAIDEN_STAGE3_REGISTRATION_WAIT_S",
            "TPU_RAIDEN_STAGE3_STATUS_PROBE_S",
            "TPU_RAIDEN_TEST_REGISTRATION_DELAY_S",
            "TPU_RAIDEN_TRANSFER_NUM_SLOTS",
            "TPU_SIDE_CHANNEL_PORT",
            "TPU_USE_RAIDEN_CONNECTOR",
            "DEBUG_TPU_LOCAL_RANK_OFFSET",
            "EXPERIMENTAL_RAIDEN_STORAGE_SKIP_PARALLELISM_CHECK",
            "RAIDEN_DISABLE_SINGLETON_WORKER",
            "RAIDEN_SHM_KEY",
            "VLLM_TPU_MOE_EARLY_REQUANT",
            "RAIDEN_STORAGE_CAPACITY_GB",
            "RAIDEN_STORAGE_PATH",
            "RAIDEN_STORAGE_PROPERTIES",
            "RAIDEN_STORAGE_TYPE",
            "SPEC_WARMUP",
            "TPU_PRECOMPILE_SPEC_MIXED",
            "TORCH_TPU_BASE_PORT",
            "TORCH_TPU_MP_RENDEZVOUS_PORT",
            "TPU_LOCAL_RANK_OFFSET",
            "TPU_SHARDED_LOAD_SYNC_EVERY",
            "TPU_HOST_MEMORY_LOG_S",
            "VLLM_TORCHTPU_IPC_KEY",
            "VLLM_TPU_DEBUG_PCP_LAYOUT",
            "VLLM_TPU_OFFLOAD_SAVE_RETRIES",
            "VLLM_TPU_OFFLOAD_WAIT_TIMEOUT_S",
            "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES",
            "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT",
            "VLLM_TPU_BLOCK_HASH_REUSE_PROMPTS",
            "VLLM_TPU_SEGMENT_TOKENIZE_FASTOKENS",
            "VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS",
            "VLLM_TPU_SEGMENT_TOKENIZE_SHARED_DIR",
            "VLLM_TPU_SEND_NEW_PROMPT_IDS",
            "VLLM_TPU_SKIP_TOKENIZER_ID_RANGE_CHECK",
            "VLLM_TPU_OFFLOAD_STORE_PARTIAL_BLOCKS",
            "TPU_OFFLOAD_REFRESH_RESIDENT_ON_STORE",
            "TPU_OFFLOAD_KEEP_EAGLE_TAIL",
            "TPU_RAIDEN_ADVERTISE_HOST",
            "TPU_RAIDEN_RESHARD_PORT_BASE",
            "TPU_RAIDEN_STORE_DISPATCH_PORT_BASE",
            "TPU_OFFLOAD_LOAD_INFLIGHT_BLOCKS",
            "TPU_DEFER_STEP",
            "TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX",
            "TPU_PREFIX_AWARE_SHORT_PROMPTS",
            "VLLM_TPU_FOLLOW_SHARED_PREFIX",
        }

        assert serving_only <= _TPU_COMPILE_ENV_IGNORED
        assert not serving_only & set(_tpu_compile_env_factors())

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
        from the chip family, and 0 sets no flag at all. (The fused MoE
        prefill kernel, set explicitly, lowers the all-reduce one; see
        test_env_override_sc_all_reduce_floor_with_prefill_kernel.)"""
        env_mock = {
            "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES": value,
            "TPU_ACCELERATOR_TYPE": "v6e-8",
            "FUSED_MOE_PREFILL_KERNEL": "0",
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

    @pytest.mark.parametrize(
        "kernel,extra_env,all_reduce,all_gather",
        [
            # The chip-family default: lowered for all-reduces with the kernel
            # set on explicitly ...
            ("1", {}, 1 << 20, 64 << 20),
            # ... but not by the kernel's default (on): this runs before the
            # model is known, and the floor would move for every model.
            (None, {}, 64 << 20, 64 << 20),
            ("0", {}, 64 << 20, 64 << 20),
            # An explicit value is kept as given, below or above 1 MiB.
            ("1", {"SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES": "12345"}, 12345, 12345),
            (
                "1",
                {"SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES": str(8 << 20)},
                8 << 20,
                8 << 20,
            ),
            # An unknown chip family sets no flag.
            ("1", {"TPU_ACCELERATOR_TYPE": "unknown-8"}, None, None),
        ],
    )
    def test_env_override_sc_all_reduce_floor_with_prefill_kernel(
        self, kernel, extra_env, all_reduce, all_gather
    ):
        """With the fused MoE prefill kernel set on, the chip-family all-reduce
        threshold is lowered to 1 MiB (not by its default); explicit values are
        kept; all-gathers keep their threshold."""
        env_mock = {
            **({} if kernel is None else {"FUSED_MOE_PREFILL_KERNEL": kernel}),
            "TPU_ACCELERATOR_TYPE": "tpu7x-16",
            **extra_env,
        }
        with patch.dict(os.environ, env_mock, clear=True):
            import vllm_torchtpu.env_override

            importlib.reload(vllm_torchtpu.env_override)

            expected = [
                f"--xla_tpu_sparse_core_{op}_offload_min_size_in_bytes={n}"
                for op, n in (("all_reduce", all_reduce), ("all_gather", all_gather))
                if n is not None
            ]
            assert self._sc_offload_flags() == expected

    @pytest.mark.parametrize(
        "extra_env,expected",
        [
            ({"TPU_ACCELERATOR_TYPE": "tpu7x-16"}, ["--xla_tpu_dvfs_p_state=7"]),
            ({"TPU_ACCELERATOR_TYPE": "v7x-8"}, ["--xla_tpu_dvfs_p_state=7"]),
            ({"TPU_ACCELERATOR_TYPE": "v6e-8"}, []),
            # A state in LIBTPU_INIT_ARGS is kept as given, not doubled.
            (
                {
                    "TPU_ACCELERATOR_TYPE": "tpu7x-16",
                    "LIBTPU_INIT_ARGS": "--xla_tpu_dvfs_p_state=3",
                },
                ["--xla_tpu_dvfs_p_state=3"],
            ),
        ],
    )
    def test_env_override_dvfs_p_state_on_tpu7x(self, extra_env, expected):
        """TPU v7 gets DVFS state 7 unless LIBTPU_INIT_ARGS names a state."""
        with patch.dict(os.environ, extra_env, clear=True):
            import vllm_torchtpu.env_override

            importlib.reload(vllm_torchtpu.env_override)

            assert [
                token
                for token in os.environ["LIBTPU_INIT_ARGS"].split()
                if token.startswith(vllm_torchtpu.env_override.DVFS_P_STATE_FLAG)
            ] == expected

    def test_env_override_user_all_reduce_flag_wins_with_prefill_kernel(self):
        """An all-reduce flag in LIBTPU_INIT_ARGS is kept as given."""
        env_mock = {
            "FUSED_MOE_PREFILL_KERNEL": "1",
            "TPU_ACCELERATOR_TYPE": "tpu7x-16",
            "LIBTPU_INIT_ARGS": (
                "--xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=4096"
            ),
        }
        with patch.dict(os.environ, env_mock, clear=True):
            import vllm_torchtpu.env_override

            importlib.reload(vllm_torchtpu.env_override)

            assert self._sc_offload_flags() == [
                "--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes="
                f"{64 << 20}",
                "--xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=4096",
            ]

    @pytest.mark.parametrize(
        "extra_env,warns",
        [
            ({}, False),
            ({"SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES": str(8 << 20)}, True),
            ({"TPU_ACCELERATOR_TYPE": "unknown-8"}, True),
        ],
    )
    def test_env_override_warns_on_high_all_reduce_floor_with_prefill_kernel(
        self, caplog, extra_env, warns
    ):
        """With the kernel on, a floor above 1 MiB (or none at all) logs one
        warning."""
        env_mock = {
            "FUSED_MOE_PREFILL_KERNEL": "1",
            "TPU_ACCELERATOR_TYPE": "tpu7x-16",
            **extra_env,
        }
        with (
            patch.dict(os.environ, env_mock, clear=True),
            caplog.at_level("WARNING", logger="vllm_torchtpu.env_override"),
        ):
            import vllm_torchtpu.env_override

            importlib.reload(vllm_torchtpu.env_override)

        messages = [
            r.getMessage()
            for r in caplog.records
            if "FUSED_MOE_PREFILL_KERNEL is on" in r.getMessage()
        ]
        assert len(messages) == (1 if warns else 0)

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

    @pytest.mark.parametrize(
        ("limit", "size", "expected"),
        [
            ("64", None, {}),
            ("0", 16, {}),
            ("-1", 16, {}),
            ("64", 16, {"xla_tpu_enable_deduplicated_calls": "DISABLED"}),
            ("64", 64, {"xla_tpu_enable_deduplicated_calls": "DISABLED"}),
            ("64", 65, {}),
        ],
    )
    def test_code_layout_overrides_follow_the_token_limit(
        self, monkeypatch, limit, size, expected
    ):
        """Only buckets of at most TPU_NO_CODE_FUNCTIONS_MAX_TOKENS tokens give
        up shared code functions; 0, a negative limit or no size keeps XLA's."""
        from vllm_torchtpu.compilation.tpu_compiler import code_layout_overrides

        monkeypatch.setenv("TPU_NO_CODE_FUNCTIONS_MAX_TOKENS", limit)
        assert code_layout_overrides(size) == expected

    def test_run_backend_compiles_inside_the_code_layout_options(self, monkeypatch):
        """The options must be active while _tpu_backend compiles a small bucket,
        and only then: a compile outside the context would silently drop them."""
        import contextlib
        import sys
        import types

        from vllm_torchtpu.compilation import tpu_compiler
        from vllm_torchtpu.compilation.tpu_compiler import TpuCompilerAdaptor

        active, seen = [], []

        @contextlib.contextmanager
        def custom_compiler_options(overrides):
            active.append(overrides)
            try:
                yield
            finally:
                active.pop()

        stub = types.ModuleType("torch_tpu._internal.compiler_options")
        stub.custom_compiler_options = custom_compiler_options
        monkeypatch.setitem(sys.modules, stub.__name__, stub)

        def fake_backend(graph, example_inputs):
            seen.append(dict(active[-1]) if active else {})
            return lambda *args: args

        monkeypatch.setattr(tpu_compiler, "_tpu_backend", fake_backend)
        monkeypatch.setenv("TPU_NO_CODE_FUNCTIONS_MAX_TOKENS", "64")
        compiler = TpuCompilerAdaptor()
        compiler._run_backend(None, [], 16)
        compiler._run_backend(None, [], 128)
        assert seen == [{"xla_tpu_enable_deduplicated_calls": "DISABLED"}, {}]
        assert not active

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
        assert replayed == ["entry-from-rank-0"]
        assert fn() == "entry-from-rank-0"
        key, path, _ = handle
        assert path == os.path.join(b.cache_dir, key)
        assert os.path.samefile(path, os.path.join(a.cache_dir, key))
        assert sorted(os.listdir(tmp_path / "hash")) == ["rank_0_0", "rank_1_0"]
        assert os.listdir(b.cache_dir) == [key]

    @staticmethod
    def _rank_graph(rank, dead=None, live_slice=False):
        """A graph with a rank baked in: in a dead view (`dead="view"`, like
        vLLM's q-replicate `_local_view`), in a dead non-view op
        (`dead="op"`), or in a live slice (`live_slice=True`)."""
        import torch

        def f(x):
            if dead == "view":
                x[..., rank * 4 : rank * 4 + 4].contiguous()
            elif dead == "op":
                torch.add(x, rank)
            if live_slice:
                return x[..., rank * 4 : rank * 4 + 4] * 2
            return x * 2 + 1

        return torch.fx.symbolic_trace(f)

    def test_a_rank_in_a_dead_view_does_not_split_the_fingerprint(self):
        from vllm_torchtpu.compilation.tpu_compiler import _graph_fingerprint

        a, b = self._rank_graph(0, dead="view"), self._rank_graph(1, dead="view")
        assert a.code != b.code  # the premise: the code carries the rank
        assert _graph_fingerprint(a) == _graph_fingerprint(b)
        # Only the hash ignores it: the graph itself keeps its dead nodes.
        assert "contiguous" in a.code

    def test_a_rank_in_a_dead_op_or_a_live_slice_splits_the_fingerprint(self):
        from vllm_torchtpu.compilation.tpu_compiler import _graph_fingerprint

        for kwargs in ({"dead": "op"}, {"live_slice": True}):
            a, b = self._rank_graph(0, **kwargs), self._rank_graph(1, **kwargs)
            assert _graph_fingerprint(a) != _graph_fingerprint(b), kwargs

    def test_a_peer_artifact_differing_in_a_dead_view_is_replayed(
        self, tmp_path, monkeypatch
    ):
        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        compile(a, self._rank_graph(0, dead="view"))
        compile(b, self._rank_graph(1, dead="view"))

        assert compiled == [0]
        assert replayed == ["entry-from-rank-0"]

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
        assert replayed == []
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
        assert replayed == []

    def test_no_peer_replay_outside_a_rank_cache_dir(self, tmp_path, monkeypatch):
        (a, b), compile, compiled, replayed = self._peer_compilers(
            tmp_path, monkeypatch
        )
        a.initialize_cache(cache_dir=str(tmp_path / "x" / "backbone"))
        b.initialize_cache(cache_dir=str(tmp_path / "y" / "backbone"))
        compile(a)
        compile(b)
        assert compiled == [0, 1]

    @pytest.mark.parametrize("peer_replay", ["0"])
    def test_peer_replay_off_compiles_every_rank_itself(
        self, tmp_path, monkeypatch, peer_replay
    ):
        """TPU_PRECOMPILE_PEER_REPLAY=0 (on by default since trial 5): no peer
        lookup, no wait, no link, and no fingerprint recorded; each rank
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
        assert replayed == []
        key, path, _ = handle
        assert not os.path.samefile(path, os.path.join(a.cache_dir, key))
        with open(path, "rb") as f:
            assert pickle.load(f).fingerprint is None
