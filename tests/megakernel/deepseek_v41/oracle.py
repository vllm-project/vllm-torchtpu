# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1-Flash reference math (``inference/model.py``, ``kernel.py``,
``engram.py`` of the DeepSeek release), ported to CPU torch for test oracles.

TileLang kernels are replaced by the math they compute. Flags name the
places where the megakernel's numerics contract differs from the release.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F


def precompute_freqs_cis(
    dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow
):
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:

        def corrected_dim(rotations):
            return (
                dim
                * math.log(original_seq_len / (rotations * 2 * math.pi))
                / (2 * math.log(base))
            )

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = (
            (torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)
        ).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    freqs = torch.outer(torch.arange(seqlen), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(x, freqs_cis, inverse=False):
    """``x [..., seq, (heads,) d]`` rotated over the trailing ``2 * freqs`` channels."""
    y = x.clone()
    rd = freqs_cis.shape[-1] * 2
    tail = torch.view_as_complex(
        y[..., -rd:].float().unflatten(-1, (-1, 2)).contiguous()
    )
    if inverse:
        freqs_cis = freqs_cis.conj()
    if tail.ndim == freqs_cis.ndim + 1:
        freqs_cis = freqs_cis.unsqueeze(-2)
    y[..., -rd:] = torch.view_as_real(tail * freqs_cis).flatten(-2).to(y.dtype)
    return y


def rms_norm(x, weight, eps):
    dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return (weight * x).to(dtype)


def e8m0(scale):
    return torch.exp2(scale.to(torch.int32).float() - 127)


def fp8_dequant(weight, scale, block=32):
    """``fp8_gemm``'s B operand: per (N block, K block) scale."""
    n, k = weight.shape
    s = e8m0(scale).repeat_interleave(block, 0).repeat_interleave(block, 1)[:n, :k]
    return weight.float() * s


def fp4_dequant(packed, scale, block=32):
    """The TPU loader's E2M1 decode: low nibble first, selects, no LUT."""
    codes = packed.to(torch.int32)

    def decode(nibble):
        exponent = (nibble >> 1) & 3
        mantissa = (nibble & 1).float()
        magnitude = torch.where(
            exponent == 0,
            mantissa * 0.5,
            torch.where(
                exponent == 1,
                1.0 + mantissa * 0.5,
                torch.where(exponent == 2, 2.0 + mantissa, 4.0 + mantissa * 2.0),
            ),
        )
        return torch.where((nibble & 8) != 0, -magnitude, magnitude)

    values = torch.stack([decode(codes & 0x0F), decode(codes >> 4)], -1).flatten(-2)
    return values * e8m0(scale).repeat_interleave(block, -1)


def act_quant(x, block=32):
    """``act_quant(..., ue8m0, inplace=True)``: FP8 32-block simulation."""
    shape = x.shape
    v = x.float().unflatten(-1, (-1, block))
    amax = v.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    s = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (v / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s
    return q.reshape(shape).to(x.dtype)


def linear(x, weight, scale=None, quant_act=False):
    """``model.linear``: FP8 weights take an FP8-simulated activation there."""
    w = fp8_dequant(weight, scale) if scale is not None else weight.float()
    if quant_act:
        x = act_quant(x)
    return F.linear(x.float(), w).to(torch.bfloat16)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, iters, eps):
    pre = torch.sigmoid(mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2 * torch.sigmoid(
        mixes[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult]
    )
    comb = mixes[..., 2 * hc_mult :].unflatten(-1, (hc_mult, hc_mult)) * hc_scale[2]
    comb = comb + hc_base[2 * hc_mult :].view(hc_mult, hc_mult)
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def compress_prefill(kv_score, norm_weight, eps, ratio, round_pooled=True):
    """``Compressor.forward`` at ``start_pos == 0`` on FP32 projections.

    The release rounds the pooled latent to BF16 before the norm
    (``round_pooled``); the TPU path normalizes the FP32 pool.
    """
    dim = norm_weight.numel()
    if ratio == 1:
        kv = kv_score[..., :dim]
        if round_pooled:
            kv = kv.to(torch.bfloat16)
        return rms_norm(kv, norm_weight, eps).to(torch.bfloat16)
    seqlen = kv_score.shape[0]
    cutoff = seqlen - seqlen % ratio
    kv, score = kv_score[:cutoff, :dim], kv_score[:cutoff, dim:]
    kv = kv.unflatten(0, (-1, ratio))
    score = score.unflatten(0, (-1, ratio))
    kv = (kv * score.softmax(dim=1)).sum(dim=1)
    if round_pooled:
        kv = kv.to(torch.bfloat16)
    return rms_norm(kv, norm_weight, eps).to(torch.bfloat16)


def index_scores(q, index_k, weights):
    """``Indexer.forward`` score: ``q [s,h,d]``, ``index_k [t,d]``, ``w [s,h]``."""
    score = torch.einsum("shd,td->sht", q.float(), index_k.float())
    return (score.relu_() * weights.unsqueeze(-1)).sum(dim=1)


def select_candidate_blocks(logits, compress_lens, topk_blocks, block_size):
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks) == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(
        -1, top.indices, top.values > -torch.inf
    )
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def topk_indices(index_score, compress_lens, index_topk):
    """Decode-step selection: ascending, unreachable ids -1."""
    topk = min(index_topk, index_score.shape[-1])
    idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
    return torch.where(idxs < compress_lens, idxs, -1).int()


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """``sparse_attn_kernel``: ``q [m,h,d]`` bf16, ``kv [n,d]`` bf16, ids ``[m,k]``.

    FP32 scores, the BF16-cast probabilities in the PV product, the FP32
    denominator with the sink, a -1e30 running-max floor.
    """
    valid = topk_idxs >= 0
    gathered = kv[topk_idxs.clamp_min(0)].float() * valid[..., None]
    scores = torch.einsum("mhd,mkd->mhk", q.float(), gathered) * softmax_scale
    scores = scores.masked_fill(~valid[:, None, :], -torch.inf)
    m = scores.amax(-1, keepdim=True).clamp_min(-1e30)
    p = torch.exp(scores - m)
    denom = p.sum(-1, keepdim=True) + torch.exp(attn_sink[None, :, None] - m)
    o = torch.einsum("mhk,mkd->mhd", p.to(torch.bfloat16).float(), gathered)
    return (o / denom).to(torch.bfloat16)


def gate(x, weight, bias, topk, route_scale):
    scores = F.linear(x.float(), weight.float())
    scores = F.softplus(scores).sqrt()
    indices = (scores + bias).topk(topk, dim=-1)[1]
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return weights * route_scale, indices


def expert(x, w1, w3, w2, swiglu_limit, weights=None):
    """``Expert.forward`` on dequantized FP32 weights, without activation quant."""
    g = F.linear(x.float(), w1).float()
    u = F.linear(x.float(), w3).float()
    u = torch.clamp(u, min=-swiglu_limit, max=swiglu_limit)
    g = torch.clamp(g, max=swiglu_limit)
    a = F.silu(g) * u
    if weights is not None:
        a = weights * a
    return F.linear(a.to(torch.bfloat16).float(), w2)


def engram_gate(x, rows, wkv, q_weight, k_weight, eps, hc_mult, dim):
    """``Engram.forward``: ``x [n, hc, dim]``, looked-up BF16 ``rows [n, cols*hd]``."""
    kv = F.linear(rows.float(), wkv).to(torch.bfloat16)
    key, value = kv.split([hc_mult * dim, dim], dim=-1)
    key = key.float().unflatten(-1, (hc_mult, dim))
    weight = q_weight.float() * k_weight.float()
    h = x.float()
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(
        key.square().mean(-1) + eps
    )
    dot = (h * weight * key).sum(-1) * rstd * dim**-0.5
    g = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    return (h + g.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype), g


def find_next_prime(start, seen):
    from sympy import isprime

    candidate = start + 1
    while not isprime(candidate) or candidate in seen:
        candidate += 1
    return candidate


def engram_primes(layer_ids, max_ngram_size, n_heads, vocab_size):
    primes, seen = [], set()
    for _ in layer_ids:
        per_ngram = []
        for _ in range(max_ngram_size - 1):
            sizes, current = [], vocab_size - 1
            for _ in range(n_heads):
                current = find_next_prime(current, seen)
                seen.add(current)
                sizes.append(current)
            per_ngram.append(tuple(sizes))
        primes.append(tuple(per_ngram))
    return primes


def hash_multipliers(layer_ids, max_ngram_size, tokenizer_vocab_size):
    max_long = np.iinfo(np.int64).max
    bound = max(1, (max_long // tokenizer_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(
            low=0, high=bound, size=(max_ngram_size,), dtype=np.int64
        )
        rows.append(torch.tensor(values * 2 + 1))
    return torch.stack(rows)


def ngram_hashes(compressed, start_pos, primes, multipliers, pad_id, max_ngram_size):
    """``NgramHashState.forward`` on a whole compressed history ``[B, L]``.

    Returns ``[B, seqlen, layers, columns]`` for positions ``start_pos ..``.
    """
    batch, length = compressed.shape
    primes = torch.tensor(primes)
    flat = primes.flatten(1)
    offsets = torch.tensor(
        np.array([np.cumsum([0, *row[:-1].tolist()]) for row in flat.numpy()])
    )
    positions = torch.arange(start_pos, length).expand(batch, -1)
    tokens, blocked = [], torch.zeros_like(positions, dtype=torch.bool)
    for shift in range(max_ngram_size):
        source = compressed.gather(1, (positions - shift).clamp_min(0))
        blocked = blocked | (positions < shift)
        tokens.append(torch.where(blocked, pad_id, source))
    tokens = torch.stack(tokens, dim=-1)
    products = tokens.unsqueeze(2) * multipliers
    rolling, hashes = products[..., 0], []
    for i in range(1, max_ngram_size):
        rolling = torch.bitwise_xor(rolling, products[..., i])
        hashes.append(rolling.unsqueeze(-1) % primes[:, i - 1])
    return torch.cat(hashes, dim=-1) + offsets
