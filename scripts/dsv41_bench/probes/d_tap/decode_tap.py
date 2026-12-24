# SPDX-License-Identifier: Apache-2.0
"""Decode routing-count tap (measurement only, never a timing arm).

Worker extension for D: `--worker-extension-cls decode_tap.TapWorker`, with this directory and
server_steps/ on PYTHONPATH and DSV41_ROUTING_TAP_OUT set. Every fused-EP MoE layer (384-expert target,
128-expert draft) gets an int32 ring [RING + 1, experts]; row RING holds the call counter. Every forward
of at most MAX_ROWS rows writes this rank's routed rows per global expert (sqrtsoftplus(logits) + score
bias, top-k; padded rows do not count). `collective_rpc("rt_dump", {"label": ...})` writes
rank-<r>-<label>.npz: per layer `c/<name>` [n, experts] oldest first, and `calls/<name>`.
"""

import os

import numpy as np

OUT_ENV = "DSV41_ROUTING_TAP_OUT"
RING = int(os.environ.get("DSV41_ROUTING_TAP_RING", "1024"))
MAX_ROWS = 1024  # decode buckets; the 2,048-row bucket is prefill
RING_ATTR = "_dsv41_decode_tap"
LAYERS: dict[str, object] = {}


def count_fn(*, topk, ring, max_rows=MAX_ROWS):
    """(buf, logits, bias) -> buf with this call's per-expert rows recorded."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    def fn(buf: jax.Array, logits: jax.Array, bias: jax.Array) -> jax.Array:
        if logits.shape[0] > max_rows:
            return buf
        experts = buf.shape[1]
        lg = logits.astype(jnp.float32)
        valid = jnp.max(lg, axis=-1) > -jnp.inf
        scores = jnp.sqrt(jax.nn.softplus(lg)) + bias.astype(jnp.float32)[None, :]
        _, ids = lax.top_k(scores, topk)
        counts = jnp.zeros((experts,), jnp.int32).at[ids.reshape(-1)].add(
            jnp.repeat(valid.astype(jnp.int32), topk)
        )
        buf = lax.dynamic_update_slice(
            buf, counts[None, :], (lax.rem(buf[ring, 0], ring), 0)
        )
        return buf.at[ring, 0].add(1)

    return fn


def unroll(buf, ring):
    """Ring buffer -> (rows oldest first, calls)."""
    n = int(buf[ring, 0])
    return (np.roll(buf[:ring], -(n % ring), axis=0) if n > ring else buf[:n]), n


def _patch():
    import torch
    from torch_tpu._internal.pallas import jax_op
    from vllm_torchtpu.layers.adapter import fused_moe_ep as ep
    from vllm_torchtpu.layers.adapter.quantization import mxfp4

    cls = mxfp4.VllmDeepseekV4Mxfp4MoEMethod
    load = cls.process_weights_after_loading
    ops: dict[int, object] = {}

    def op_for(topk):
        if topk not in ops:
            op = jax_op(
                f"dsv41_decode_tap::counts_k{topk}",
                count_fn(topk=topk, ring=RING),
                donate_argnums=(0,),
            )
            op.register_fake(lambda buf, *a: torch.empty_like(buf))
            ops[topk] = op
        return ops[topk]

    def process_weights_after_loading(self, layer):
        load(self, layer)
        name = getattr(layer, "layer_name", "") or f"unnamed{len(LAYERS)}"
        if getattr(self, ep.FUSED_MOE_EP_OP_ATTR, None) is None:
            return
        if ep.score_bias_operand(layer) is None or getattr(layer, "hash_indices_table", None) is not None:
            print(f"DSV41_DECODE_TAP skipped {name}: not score-routed", flush=True)
            return
        experts = int(layer.global_num_experts)
        layer.register_buffer(
            RING_ATTR,
            torch.zeros((RING + 1, experts), dtype=torch.int32, device=layer.w13_weight.device),
            persistent=False,
        )
        layer._dsv41_decode_tap_op = op_for(int(layer.moe_config.experts_per_token))
        if name in LAYERS:  # the drafter's layers may reuse the target's names
            name = f"{name}#e{experts}"
        LAYERS[name] = layer
        print(f"DSV41_DECODE_TAP {name} experts={experts}", flush=True)

    def tapped(forward):
        def run(self, layer, x, router_logits, *args, **kwargs):
            ring = getattr(layer, RING_ATTR, None)
            if ring is not None:
                logits = ep._route_padded_rows_nowhere(router_logits)
                ring.copy_(layer._dsv41_decode_tap_op(ring, logits, ep.score_bias_operand(layer)))
            return forward(self, layer, x, router_logits, *args, **kwargs)

        return run

    cls.process_weights_after_loading = process_weights_after_loading
    cls._forward_monolithic_tpu = tapped(cls._forward_monolithic_tpu)
    cls.forward_monolithic_with_shared_expert = tapped(cls.forward_monolithic_with_shared_expert)


def dump(rank, label):
    out = os.environ[OUT_ENV]
    os.makedirs(out, exist_ok=True)
    data = {}
    for name, layer in LAYERS.items():
        rows, calls = unroll(getattr(layer, RING_ATTR).cpu().numpy(), RING)
        data[f"c/{name}"], data[f"calls/{name}"] = rows.astype(np.int16), calls
    path = os.path.join(out, f"rank-{rank}-{label}.npz")
    np.savez_compressed(path, **data)
    return {"path": path, "layers": len(LAYERS), "calls": sorted({int(v) for k, v in data.items() if k[:6] == "calls/"})}


if os.environ.get(OUT_ENV):
    _patch()

from server_step_worker import ServerStepWorker  # noqa: E402


class TapWorker(ServerStepWorker):
    def rt_dump(self, label: str = "tap"):
        return dump(int(self.vllm_config.parallel_config.data_parallel_rank), label)
