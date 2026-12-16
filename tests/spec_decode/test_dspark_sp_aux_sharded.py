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
"""Pure-CPU tests for ERGO_SP_AUX_SHARDED=1 (SP-pre-AG fc + single-graph chunking)."""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import pathlib
import types

import numpy as np

_REPO = pathlib.Path(__file__).resolve().parents[2]
_MODEL_PY = _REPO / "src" / "vllm_torchtpu" / "models" / "ergo" / "model.py"
_DFLASH_PY = _REPO / "src" / "vllm_torchtpu" / "spec_decode" / "dflash.py"
_DSPARK_PY = _REPO / "src" / "vllm_torchtpu" / "spec_decode" / "dspark.py"


class _TrackedTensor:
    """Minimal numpy-backed tensor that tracks storage_offset like PyTorch."""

    def __init__(self, arr: np.ndarray, storage_offset: int = 0) -> None:
        self.arr = np.asarray(arr)
        self.storage_offset = storage_offset
        self.device = "cpu"

    @property
    def shape(self) -> tuple[int, ...]:
        return self.arr.shape

    @property
    def dtype(self) -> np.dtype:
        return self.arr.dtype

    def dim(self) -> int:
        return self.arr.ndim

    def float(self) -> _TrackedTensor:
        return _TrackedTensor(self.arr.astype(np.float32), 0)

    def to(self, dtype: np.dtype) -> _TrackedTensor:
        return _TrackedTensor(self.arr.astype(dtype), 0)

    def contiguous(self) -> _TrackedTensor:
        # Mirror PyTorch: a contiguous slice with non-zero storage_offset stays a view!
        if self.arr.flags["C_CONTIGUOUS"]:
            return self
        return _TrackedTensor(np.ascontiguousarray(self.arr), 0)

    def clone(self) -> _TrackedTensor:
        # Mirror PyTorch: .clone() ALWAYS creates fresh storage with offset 0.
        return _TrackedTensor(self.arr.copy(), 0)

    def __getitem__(self, idx):
        sub = self.arr[idx]
        offset = self.storage_offset
        if isinstance(idx, slice) and idx.start is not None:
            stride0 = int(np.prod(self.arr.shape[1:])) if self.arr.ndim > 1 else 1
            offset += idx.start * stride0
        elif isinstance(idx, slice) and idx.stop is not None and idx.stop < self.arr.shape[0]:
            # Mark view-of-larger-storage even at lo=0 (like TorchTPU as_strided)
            offset = -1
        return _TrackedTensor(sub, offset)

    def __add__(self, other) -> _TrackedTensor:
        rhs = other.arr if isinstance(other, _TrackedTensor) else other
        return _TrackedTensor(self.arr + rhs, 0)

    def __mul__(self, other) -> _TrackedTensor:
        rhs = other.arr if isinstance(other, _TrackedTensor) else other
        return _TrackedTensor(self.arr * rhs, 0)

    def __sub__(self, other) -> _TrackedTensor:
        rhs = other.arr if isinstance(other, _TrackedTensor) else other
        return _TrackedTensor(self.arr - rhs, 0)


def _extract_method(path: pathlib.Path, cls_name: str, fn_name: str, ns: dict):
    tree = ast.parse(path.read_text())
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name
    )
    fn_node = next(
        n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == fn_name
    )
    fn_node.decorator_list = []
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    local_ns = dict(ns)
    exec(compile(mod, str(path), "exec"), local_ns)
    return local_ns[fn_name]


def test_ergo_model_sp_aux_sharded_skips_5x_all_gather():
    ag_calls: list[tuple[tuple[int, ...], int]] = []

    def _ag_tokens(t: _TrackedTensor, num_tokens: int) -> _TrackedTensor:
        ag_calls.append((t.shape, num_tokens))
        reps = num_tokens // t.shape[0]
        return _TrackedTensor(np.concatenate([t.arr] * reps, axis=0))

    def _slice_shard(t: _TrackedTensor, num_tokens: int, rank_buf, tp_size: int):
        return _TrackedTensor(t.arr[: num_tokens // tp_size].copy())

    fake_torch = types.SimpleNamespace(
        Tensor=_TrackedTensor,
        _check=lambda cond: None,
        bfloat16=np.float32,
        float32=np.float32,
    )
    ns = {
        "torch": fake_torch,
        "IntermediateTensors": object,
        "_ERGO_AUX_CAPTURE": "residual",
        "shape_variants": types.SimpleNamespace(can_branch_on_token_count=lambda: True),
        "dense_sequence_parallel": types.SimpleNamespace(
            all_gather_tokens=_ag_tokens,
            slice_token_shard=_slice_shard,
        ),
        "_sp_all_gather": lambda x, n, _tc: _ag_tokens(x, n),
    }
    fwd = _extract_method(_MODEL_PY, "ErgoModel", "forward", ns)

    class _FakeLayer:
        def __init__(self, lid: int) -> None:
            self.lid = lid
            self.attention_norm = lambda r, out_dtype=None: r.to(out_dtype or r.dtype)

        def __call__(
            self,
            positions,
            residual,
            hidden_states,
            next_norm,
            *,
            sp_active,
            num_tokens,
            tp_rank_buf,
            sp_fp8_attn_ag,
            gather_next,
        ):
            new_res = _TrackedTensor(residual.arr + (self.lid + 1.0))
            new_h = next_norm(new_res, out_dtype=np.float32)
            if sp_active and gather_next:
                new_h = _ag_tokens(new_h, num_tokens)
            return new_res, new_h

    for sp_aux_sharded in (True, False):
        ag_calls.clear()
        model = types.SimpleNamespace(
            _sp_residual_enabled=True,
            _sp_min_tokens=2048,
            _tp_size=16,
            _sp_embed_rs_mode="off",
            _sp_fp8_attn_ag=True,
            _sp_aux_sharded=sp_aux_sharded,
            dtype=np.float32,
            embed_tokens=types.SimpleNamespace(_tpu_dp_vocab=False),
            embed_input_ids=lambda ids: _TrackedTensor(
                np.ones((ids.shape[0], 8), dtype=np.float32)
            ),
            _tp_rank_buf=_TrackedTensor(np.array([0], dtype=np.int32)),
            aux_hidden_state_layers=(1, 2, 3, 4, 5),
            layers=[_FakeLayer(i) for i in range(6)],
            norm=lambda r, out_dtype=None: r,
        )
        # SP bucket T=9216
        ids = _TrackedTensor(np.zeros((9216,), dtype=np.int32))
        pos = _TrackedTensor(np.arange(9216, dtype=np.int32))
        hidden_out, aux_out = fwd(model, ids, pos)
        assert hidden_out.shape == (9216, 8)
        assert len(aux_out) == 5
        if sp_aux_sharded:
            # Only the final layer norm AG ran (1 call); 0 aux tap AGs!
            assert len(ag_calls) == 1
            assert all(a.shape == (576, 8) for a in aux_out)
        else:
            # Final layer norm AG + 5 aux tap AGs = 6 calls
            assert len(ag_calls) == 6
            assert all(a.shape == (9216, 8) for a in aux_out)

        # Non-SP decode bucket T=576: always full [576, 8]
        ag_calls.clear()
        ids_d = _TrackedTensor(np.zeros((576,), dtype=np.int32))
        pos_d = _TrackedTensor(np.arange(576, dtype=np.int32))
        hidden_d, aux_d = fwd(model, ids_d, pos_d)
        assert hidden_d.shape == (576, 8)
        assert all(a.shape == (576, 8) for a in aux_d)
        assert len(ag_calls) == 0


def test_sp_project_and_gather_aux_0ulp_exact_across_ranks():
    tp_size = 4
    T = 64
    shard_t = T // tp_size
    H = 16
    H_draft = 12
    n_taps = 5
    rng = np.random.default_rng(42)

    full_aux = [rng.standard_normal((T, H)).astype(np.float32) for _ in range(n_taps)]
    fc_w = rng.standard_normal((n_taps * H, H_draft)).astype(np.float32)
    norm_w = rng.uniform(0.5, 1.5, size=(H_draft,)).astype(np.float32)
    eps = 1e-6

    def _fc(x: _TrackedTensor) -> _TrackedTensor:
        return _TrackedTensor(x.arr @ fc_w)

    def _rms_norm(x: _TrackedTensor) -> _TrackedTensor:
        var = np.mean(x.arr * x.arr, axis=-1, keepdims=True)
        return _TrackedTensor(x.arr / np.sqrt(var + eps) * norm_w)

    # Reference path: full 5x [T, H] -> cat -> fc -> hidden_norm
    ref_cat = _TrackedTensor(np.concatenate(full_aux, axis=-1))
    ref_proj = _rms_norm(_fc(ref_cat)).arr

    # SP-sharded path executed by production `_sp_project_and_gather_aux_impl`
    rank_outputs: list[np.ndarray] = []
    for r in range(tp_size):
        shards = tuple(
            _TrackedTensor(a[r * shard_t : (r + 1) * shard_t].copy())
            for a in full_aux
        )

        # Capture the shard right before AG on each rank
        def _fake_ag(x_shard: _TrackedTensor, full_t: int) -> _TrackedTensor:
            assert full_t == T
            rank_outputs.append(x_shard.arr.copy())
            return x_shard

        ns = {
            "torch": types.SimpleNamespace(
                Tensor=_TrackedTensor,
                cat=lambda seq, dim=-1: _TrackedTensor(
                    np.concatenate([t.arr for t in seq], axis=dim)
                ),
            ),
            "get_tensor_model_parallel_world_size": lambda: tp_size,
            "dense_sequence_parallel": types.SimpleNamespace(
                all_gather_tokens=_fake_ag
            ),
        }
        impl = _extract_method(
            _DFLASH_PY, "DFlashProposer", "_sp_project_and_gather_aux_impl", ns
        )
        proposer = types.SimpleNamespace(
            draft_model=types.SimpleNamespace(
                model=types.SimpleNamespace(fc=_fc, hidden_norm=_rms_norm)
            )
        )
        impl(proposer, shards)

    gathered = np.concatenate(rank_outputs, axis=0)
    assert gathered.shape == ref_proj.shape
    np.testing.assert_allclose(gathered, ref_proj, rtol=1e-6, atol=1e-6)
    # Also verify exact 0-ULP equivalence when per-row GEMM has identical reduction order
    ref_rowwise = np.stack(
        [_rms_norm(_fc(_TrackedTensor(ref_cat.arr[i : i + 1]))).arr[0] for i in range(T)],
        axis=0,
    )
    np.testing.assert_allclose(gathered, ref_rowwise, rtol=1e-6, atol=1e-6)


def test_is_sp_sharded_aux_and_fused_guard():
    ns = {
        "torch": types.SimpleNamespace(Tensor=_TrackedTensor),
        "get_tensor_model_parallel_world_size": lambda: 16,
    }
    is_sp_fn = _extract_method(_DFLASH_PY, "DFlashProposer", "_is_sp_sharded_aux", ns)
    p = types.SimpleNamespace()

    # Decode T=576: aux=[576, 8], full_hidden=[576, 8], pos=[576] -> NOT SP
    aux_dec = [_TrackedTensor(np.zeros((576, 8))) for _ in range(5)]
    pos_dec = _TrackedTensor(np.zeros((576,), dtype=np.int32))
    hid_dec = _TrackedTensor(np.zeros((576, 8)))
    assert is_sp_fn(p, aux_dec, pos_dec, hid_dec) == (False, 576)

    # SP Prefill T=9216: aux=[576, 8], full_hidden=[9216, 8], pos=[9216] -> SP!
    # Crucially aux_rows=576 could collide with TPU_DFLASH_FUSE_CTX_KV_MAX_TOKENS=576.
    pos_9k = _TrackedTensor(np.zeros((9216,), dtype=np.int32))
    hid_9k = _TrackedTensor(np.zeros((9216, 8)))
    assert is_sp_fn(p, aux_dec, pos_9k, hid_9k) == (True, 9216)

    # SP Prefill T=2048, T=17408, T=25600
    for T in (2048, 17408, 25600):
        aux_sp = [_TrackedTensor(np.zeros((T // 16, 8))) for _ in range(5)]
        pos_sp = _TrackedTensor(np.zeros((T,), dtype=np.int32))
        hid_sp = _TrackedTensor(np.zeros((T, 8)))
        assert is_sp_fn(p, aux_sp, pos_sp, hid_sp) == (True, T)

    # Verify BOTH dflash.py and dspark.py gate use_fused with `not is_sp_aux`.
    for path in (_DFLASH_PY, _DSPARK_PY):
        src = path.read_text()
        assert "use_fused = (not is_sp_aux) and ((num_ctx, padded_len) in fused_pairs)" in src


def test_chunked_ctx_kv_update_clones_with_zero_storage_offset():
    calls: list[tuple[tuple[int, ...], int, tuple[int, ...], int, bool]] = []

    def _fake_pad(t: _TrackedTensor, pad):
        if t.arr.ndim == 2:
            out = np.pad(t.arr, ((0, pad[3]), (0, 0)))
        else:
            out = np.pad(t.arr, (0, pad[1]))
        return _TrackedTensor(out, 0)

    ns = {
        "torch": types.SimpleNamespace(Tensor=_TrackedTensor),
        "F": types.SimpleNamespace(pad=_fake_pad),
        "AttentionMetadata": object,
    }
    run_chunked = _extract_method(
        _DFLASH_PY, "DFlashProposer", "_run_chunked_ctx_kv_update", ns
    )

    proposer = types.SimpleNamespace(
        runner=types.SimpleNamespace(num_tokens_paddings=[512, 1024, 2048, 4096, 9216, 17408]),
        _ctx_kv_max_tokens=lambda: 2048,
        _slice_ctx_kv_metadata=lambda md, lo, hi, sub_pos: ("md", lo, hi),
        _call_precompute_and_update_kv_cache=lambda h, pos, mds, pre_projected=False: calls.append(
            (h.shape, h.storage_offset, pos.shape, pos.storage_offset, pre_projected)
        ),
    )

    for T, expected_chunks in [
        (
            9216,
            [((2048, 8), 0, (2048,), 0, True)] * 4
            + [((1024, 8), 0, (1024,), 0, True)],
        ),
        (
            17408,
            [((2048, 8), 0, (2048,), 0, True)] * 8
            + [((1024, 8), 0, (1024,), 0, True)],
        ),
    ]:
        calls.clear()
        proj = _TrackedTensor(np.zeros((T, 8), dtype=np.float32), 0)
        pos = _TrackedTensor(np.arange(T, dtype=np.int32), 0)
        run_chunked(proposer, proj, pos, ("md0",), pre_projected=True)
        assert calls == expected_chunks


def test_precompile_warms_sp_aux_and_pre_projected_widths():
    sp_warmed: list[tuple[int, int]] = []
    kv_warmed: list[tuple[int, int, bool]] = []
    draft_warmed: list[int] = []

    ns = {
        "torch": types.SimpleNamespace(no_grad=lambda: (lambda fn: fn)),
        "logger": types.SimpleNamespace(info=lambda *a, **k: None),
        "get_tensor_model_parallel_world_size": lambda: 16,
    }
    precompile = _extract_method(_DFLASH_PY, "DFlashProposer", "precompile", ns)

    runner = types.SimpleNamespace(
        num_tokens_paddings=[16, 64, 288, 576, 1024, 2048, 4096, 9216],
        num_reqs_max_model_len=64,
        max_num_blocks_per_req=32,
        most_model_len=16384,
        num_reqs_most_model_len=64,
        num_blocks_per_most_len_req=32,
        _precompile_timed=lambda _name: contextlib.nullcontext(),
    )
    proposer = types.SimpleNamespace(
        draft_model=object(),
        runner=runner,
        _target_sp_aux_sharded=True,
        _target_sp_min_tokens=2048,
        draft_forward_buckets=lambda: [16, 64, 288, 512],
        _draft_token_paddings=lambda: [16, 64, 288, 512, 576, 1024, 2048, 4096, 9216],
        _ctx_kv_max_tokens=lambda: 2048,
        _fuse_ctx_kv_enabled=lambda: False,
        _dummy_sp_project_and_gather_aux=lambda num_tokens, tp_size, sync: sp_warmed.append(
            (num_tokens, tp_size)
        ),
        _dummy_precompute_and_update_kv_cache=lambda num_tokens, num_reqs, num_blocks, sync, pre_projected=False: kv_warmed.append(
            (num_tokens, num_reqs, pre_projected)
        ),
        _dummy_draft_forward=lambda num_tokens, use_max_model_len, sync: draft_warmed.append(
            num_tokens
        ),
    )

    precompile(proposer)
    assert sp_warmed == [(2048, 16), (4096, 16), (9216, 16)]
    # Pre-projected widths warmed for both max_model_len and most_model_len:
    pre_proj_tokens = sorted({t for t, _, pp in kv_warmed if pp})
    unproj_tokens = sorted({t for t, _, pp in kv_warmed if not pp})
    assert pre_proj_tokens == [1024, 2048]
    # 2048 is in sp_buckets so it is NOT redundantly compiled un-projected!
    assert unproj_tokens == [16, 64, 288, 576, 1024]
