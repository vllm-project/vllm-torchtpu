"""Qwen3.8-Flash-Next (qwen4_exp) text-decoder geometry; spec: q38-jax-prefill-spec.md."""
from __future__ import annotations

import jax.numpy as jnp

H = 2560
S = 4  # hc_count
HS = S * H
HC_RANK = 320
LAYERS = 48
QSA_EVERY = 4  # layers 3, 7, ..., 47
PLE_LAYER = 1  # (layer_idx + 1) in ple_layer_ids=[2]
EPS = 1e-6

# QSA
NQ, NKV, HD = 24, 2, 256
ROT = 64
ROPE_THETA = 1e7
NIDX, DIDX = 4, 128
COMPRESS = 4
BUDGET = 2048
TOPK_BLOCKS = BUDGET // COMPRESS  # 512
SEL = BUDGET + COMPRESS - 1  # 2048 selected + up to 3 open-group tokens
KV_ROW = COMPRESS * NKV * HD  # one KV cache row: a group of 4 tokens

# GDN
HK, HV, DK, DV = 16, 48, 128, 128
KEY_DIM, VAL_DIM = HK * DK, HV * DV
CONV_DIM = 2 * KEY_DIM + VAL_DIM  # 10240
CONV_K = 4

# MoE
E, TOPK, FF = 512, 10, 640
SHARED_FF = 640
QBLOCK = 128  # fp8 weight block / activation group

# PLE
PLE_CONV_K, PLE_DIL = 4, 3
PLE_STATE = (PLE_CONV_K - 1) * PLE_DIL  # 9

VOCAB = 248320
BF16, F32, FP8 = jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn
FP8_MAX = 448.0


def is_qsa(layer: int) -> bool:
    return layer % QSA_EVERY == QSA_EVERY - 1


QSA_LAYERS = tuple(i for i in range(LAYERS) if is_qsa(i))
GDN_LAYERS = tuple(i for i in range(LAYERS) if not is_qsa(i))
N_QSA, N_GDN = len(QSA_LAYERS), len(GDN_LAYERS)
