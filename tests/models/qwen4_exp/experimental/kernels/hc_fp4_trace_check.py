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
"""TPU check: under QWEN4_EXP_FP4_DENSE every row count's trace of an HC mix +
combine_mix lifts the same module tensors in the same order (the shape-variant
hand-over refuses a bucket whose inputs differ, j-f1959a2e-e45d-41da-9178).

Two GatedResidual modules (attn with combine, mlp) at Qwen3.8 shapes, the served
HC decode env, torch.compile with a recording backend at 16 rows (fused decode
mix) and 2048 rows (not fused). Checks: equal lifted-tensor signatures with the
FP4 anchor; a must-fail control without it; 2048-row outputs equal to the
unarmed module's (the large-row branch keeps BF16 numerics); 16-row outputs
close to the unarmed BF16 fused mix. Run as a script; prints PASS/FAIL lines.
"""

import json
import os
import sys

os.environ.setdefault("TPU_QWEN4_HC_DECODE_FUSED", "1")
os.environ.setdefault("TPU_QWEN4_HC_DECODE_COMPARE", "1")
os.environ.setdefault("TPU_QWEN4_HC_DECODE_FOLD", "1")
os.environ.setdefault("TPU_QWEN4_HC_DECODE_UP_T", "1")
os.environ.setdefault("TPU_QWEN4_HC_DECODE_TILE_ROWS", "512")
os.environ.setdefault("QWEN4_EXP_FP4_DENSE", "1")

import torch  # noqa: E402
import torch_tpu  # noqa: E402,F401

from vllm_torchtpu.models.qwen4_exp.experimental import hyperconnection as hcm  # noqa: E402

FAIL = []


def check(name, ok, **info):
    if not ok:
        FAIL.append(name)
    print(("PASS " if ok else "FAIL ") + name + " " + json.dumps(info, default=str), flush=True)


class Pair(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn = hcm.GatedResidual(cfg, layer_idx=0, role="attn")
        self.mlp = hcm.GatedResidual(cfg, layer_idx=0, role="mlp")

    def forward(self, x, block):
        mixed, res = self.attn.mix(x)
        mixed2, res2 = self.attn.combine_mix(block + mixed, res, self.mlp)
        return mixed2, res2[0]


def signature(model, x, block):
    """Lifted module tensors (shape, dtype) of every graph, in order, and the outputs."""
    torch._dynamo.reset()
    sig = []

    def backend(gm, example_inputs):
        for node, ex in zip(
            [n for n in gm.graph.nodes if n.op == "placeholder"], example_inputs
        ):
            if "self" in node.name.lower() or "parameters" in node.name or "buffers" in node.name:
                sig.append((tuple(ex.shape), str(ex.dtype)))
        return gm.forward

    f = torch.compile(model, backend=backend, dynamic=False)
    out = f(x, block)
    return sig, [o.cpu() for o in out]


def main():
    cfg = hcm.HyperConnectionConfig(
        hc_count=4, hidden_size=2560, hc_lowrank=320, hc_per_branch_norm=True
    )
    torch.manual_seed(0)
    model = Pair(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_((torch.randn_like(p, dtype=torch.float32) * 0.02).to(p.dtype))
    dev = torch.device("tpu")
    model = model.to(dev)
    for m in (model.attn, model.mlp):
        m.transpose_up_weight()
    check("decode ops built", model.attn._decode_mix_op is not None)
    xs = {
        t: (
            torch.randn(t, 4 * 2560).to(torch.bfloat16).to(dev),
            torch.randn(t, 2560).to(torch.bfloat16).to(dev),
        )
        for t in (16, 2048)
    }
    base = {t: signature(model, *xs[t]) for t in xs}
    check(
        "unarmed: equal signatures (sanity)",
        base[16][0] == base[2048][0],
        n16=len(base[16][0]),
        n2048=len(base[2048][0]),
    )
    armed = [m.arm_fp4() for m in (model.attn, model.mlp)]
    check("armed", all(armed))
    got = {t: signature(model, *xs[t]) for t in xs}
    s16, s2048 = got[16][0], got[2048][0]
    check(
        "armed: equal signatures 16 vs 2048",
        s16 == s2048,
        n16=len(s16),
        n2048=len(s2048),
        diff=[(i, a, b) for i, (a, b) in enumerate(zip(s16, s2048)) if a != b][:6],
    )
    check("armed: fp4 tensors lifted", any(d == "torch.float4_e2m1fn_x2" for _, d in s16), sig16=s16)
    for o, (a, b) in enumerate(zip(got[2048][1], base[2048][1])):
        check(f"2048 rows output {o} == unarmed", bool(torch.equal(a.float(), b.float())))
    for o, (a, b) in enumerate(zip(got[16][1], base[16][1])):
        err = float((a.float() - b.float()).abs().max() / b.float().abs().max())
        check(f"16 rows output {o} close to BF16", err < 3e-2, rel_err=err)
    # Must-fail control: without the anchor the signatures differ again.
    keep = hcm.GatedResidual._fp4_anchor
    hcm.GatedResidual._fp4_anchor = lambda self, h: h
    try:
        c16, c2048 = signature(model, *xs[16])[0], signature(model, *xs[2048])[0]
        check("control (no anchor): signatures differ", c16 != c2048, n16=len(c16), n2048=len(c2048))
    finally:
        hcm.GatedResidual._fp4_anchor = keep


if __name__ == "__main__":
    main()
    print("FAILED " + json.dumps(FAIL) if FAIL else "ALL PASS", flush=True)
    sys.exit(1 if FAIL else 0)
