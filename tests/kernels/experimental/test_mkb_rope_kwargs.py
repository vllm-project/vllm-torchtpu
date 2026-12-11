# SPDX-License-Identifier: Apache-2.0
"""MKB layer stage 1 binds qk_norm_rope._kernel by keyword (layer.py); a new keyword-only argument there must be
bound too (c32 merge added rotate_q, which the MKB rope leaves off: q is rotated by its own stage)."""

import inspect
import re
from pathlib import Path

from vllm_torchtpu.kernels.experimental.mkb import layer
from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qnr


def test_layer_binds_every_rope_keyword():
    kw = {n for n, p in inspect.signature(qnr._kernel).parameters.items() if p.kind is p.KEYWORD_ONLY}
    src = Path(layer.__file__).read_text()
    m = re.search(r"functools\.partial\(qnr\._kernel,(.*?)\)\n", src, re.S)
    assert m, "rope partial not found in mkb/layer.py"
    bound = set(re.findall(r"(\w+)=", m.group(1)))
    assert kw <= bound, kw - bound
    assert "rotate_q=False" in m.group(1)
