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
"""Residual-stream capture in vLLM workers (`worker_extension_cls`).

The backbone returns its residual stream through vLLM's auxiliary hidden
states (the EAGLE-3 mechanism): with every layer id registered before the
forward is compiled, the compiled forward returns the stream after the
embedding and after each decoder layer, already reduced over TP, next to the
final-norm output. With `sublayers`, a forward hook on each layer's
`post_attention_layernorm` adds the stream after the attention residual add
(the fused add+norm's residual output) to the same list.

A forward hook on the top-level model copies the rows of the wanted
positions to the host on the first TP rank, for one request at a time:
`rl_parity_hidden_begin(positions)` before `generate`, and
`rl_parity_hidden_end(path)` after it, which writes them to `path`.
"""

import os
from typing import Any

import numpy as np
import torch

SUBLAYERS_ENV = "RL_PARITY_HIDDEN_SUBLAYERS"


def _backbone(model: torch.nn.Module) -> torch.nn.Module:
    found = [
        m
        for m in model.modules()
        if hasattr(m, "aux_hidden_state_layers") and hasattr(m, "layers")
    ]
    if len(found) != 1:
        raise NotImplementedError(
            f"hidden-state capture needs one backbone with vLLM's "
            f"aux_hidden_state_layers (EAGLE-3 support); found {len(found)} in "
            f"{type(model).__name__}."
        )
    return found[0]


def _install_sublayer_capture(backbone: torch.nn.Module) -> None:
    """Appends each layer's post-attention stream before its output stream."""
    stash: dict[str, torch.Tensor] = {}

    def keep_mid(module, inputs, output):
        if not isinstance(output, tuple) or len(output) != 2:
            raise NotImplementedError(
                "post_attention_layernorm returned no (normed, residual) pair; "
                f"set {SUBLAYERS_ENV}=0 to capture whole layers only."
            )
        stash["mid"] = output[1]

    for layer in backbone.layers:
        layer.post_attention_layernorm.register_forward_hook(keep_mid)

    def maybe_add(aux, layer_idx, hidden_states, residual):
        mid = stash.pop("mid", None)
        if mid is not None:
            aux.append(mid)
        aux.append(hidden_states + residual if residual is not None else hidden_states)
        return aux

    backbone._maybe_add_hidden_state = maybe_add


def _host_bits(t: torch.Tensor) -> np.ndarray:
    t = t.detach().cpu()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy().view(np.uint16)
    return t.float().numpy()


class HiddenCaptureExtension:
    """Mixed into the vLLM worker class by `worker_extension_cls`."""

    def init_worker_extension(self) -> None:
        runner = self.model_runner
        load_model = runner.load_model
        self._rlp_wanted: set[int] | None = None
        self._rlp_rows: list[tuple[np.ndarray, np.ndarray]] = []

        def load_and_register() -> None:
            load_model()
            backbone = _backbone(runner.model)
            num_layers = len(backbone.layers)
            sublayers = os.environ.get(SUBLAYERS_ENV, "0") == "1"
            if sublayers:
                _install_sublayer_capture(backbone)
            # Before warmup compiles the forward, so it returns the stream.
            backbone.aux_hidden_state_layers = tuple(range(num_layers + 1))
            expected = 1 + num_layers * (2 if sublayers else 1)
            runner.model.register_forward_hook(
                lambda module, args, kwargs, output: self._rlp_take(
                    kwargs, output, expected
                ),
                with_kwargs=True,
            )

        runner.load_model = load_and_register

    def _rlp_take(self, kwargs: dict[str, Any], output: Any, expected: int) -> None:
        from vllm.distributed.parallel_state import get_tp_group

        if self._rlp_wanted is None:
            return
        if isinstance(output, (tuple, list)) and len(output) == 1:
            output = output[0]
        if not isinstance(output, (tuple, list)) or len(output) != 2:
            raise RuntimeError(
                "the compiled forward returned no auxiliary hidden states; it "
                "was compiled before the capture registered its layers (clear "
                "the compile cache)."
            )
        final, aux = output
        if len(aux) != expected:
            raise RuntimeError(
                f"the forward returned {len(aux)} auxiliary hidden states, "
                f"expected {expected}."
            )
        runner = self.model_runner
        if runner.input_batch.num_reqs != 1:
            raise RuntimeError(
                "hidden-state capture scores one request at a time; got "
                f"{runner.input_batch.num_reqs}."
            )
        if not get_tp_group().is_first_rank:
            return
        n = int(runner.query_start_loc_np[1])
        positions = kwargs["positions"]
        positions = (positions[0] if positions.dim() == 2 else positions)[:n]
        positions = positions.cpu().numpy().astype(np.int64)
        rows = np.flatnonzero(np.isin(positions, list(self._rlp_wanted)))
        if rows.size == 0:
            return
        points = [_host_bits(t)[rows] for t in (*aux, final)]
        self._rlp_rows.append((positions[rows], np.stack(points, axis=1)))

    def rl_parity_hidden_begin(self, positions: list[int]) -> None:
        self._rlp_wanted = set(positions)
        self._rlp_rows = []

    def rl_parity_hidden_end(self, path: str) -> int | None:
        """Writes the captured rows to `path`; the number of rows, or None on
        ranks that do not copy them."""
        from vllm.distributed.parallel_state import get_tp_group

        self._rlp_wanted = None
        rows, self._rlp_rows = self._rlp_rows, []
        if not get_tp_group().is_first_rank:
            return None
        if not rows:
            raise RuntimeError("no forward captured a wanted position.")
        positions = np.concatenate([p for p, _ in rows])
        vectors = np.concatenate([v for _, v in rows])
        order = np.argsort(positions, kind="stable")
        np.savez(path, positions=positions[order], vectors=vectors[order])
        return int(positions.size)
