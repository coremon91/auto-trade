"""Sampled forecasts from Kronos (https://github.com/shiyu-coder/Kronos, MIT), a model pretrained on candlesticks up to June 2024.

The published predictor re-reads the whole history for every future bar and returns only the average path. This runs the
same network with a key/value cache and returns every path; tests/test_kronos.py checks it against the original code.
Code and weights are pinned, so the same candles always give the same forecast.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO, COMMIT = "https://github.com/shiyu-coder/Kronos", "67b630e67f6a18c9e9be918d9b4337c960db1e9a"
WEIGHTS = {"Kronos-base": "2b554741eca47781b64468546e77fef3e85130e6", "Kronos-Tokenizer-base": "0e0117387f39004a9016484a186a908917e22426"}
CACHE = Path.home() / ".cache" / "kronos"


def load():
    """(tokenizer, model); downloads about 430 MB the first time"""
    import os
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # the plain download host is enough
    from huggingface_hub import snapshot_download

    src = CACHE / "src"
    if not (src / ".git").exists():
        subprocess.run(["git", "clone", "-q", REPO, str(src)], check=True)
    subprocess.run(["git", "-C", str(src), "checkout", "-q", COMMIT], check=True)
    if str(src) not in sys.path:
        sys.path.append(str(src))
    from model import Kronos, KronosTokenizer

    get = lambda n: snapshot_download("NeoQuasar/" + n, revision=WEIGHTS[n], allow_patterns=["*.json", "*.safetensors"])
    return KronosTokenizer.from_pretrained(get("Kronos-Tokenizer-base")).eval(), Kronos.from_pretrained(get("Kronos-base")).eval()


def _stamps(t: pd.DatetimeIndex) -> np.ndarray:
    return np.stack([t.minute, t.hour, t.day_of_week, t.day, t.month], 1)


def _rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def _split(x, at):
    return x.view(x.shape[0], x.shape[1], at.n_heads, at.head_dim).transpose(1, 2)


def _pick(logits, top_p=0.9):
    s, i = torch.sort(logits, descending=True)
    drop = F.softmax(s, -1).cumsum(-1) > top_p
    drop[:, 1:] = drop[:, :-1].clone()
    drop[:, 0] = False
    return i.gather(1, torch.multinomial(F.softmax(s.masked_fill(drop, -torch.inf), -1), 1))


@torch.inference_mode()
def paths(tok, m, x: np.ndarray, past: pd.DatetimeIndex, future: pd.DatetimeIndex, n: int, seed: int = 0, force=None):
    """x: coins x bars x (open, high, low, close, volume, amount). Returns coins x n x future bars x the same six.
    With `force` (two token tables) nothing is sampled and the raw logits come back, for the test."""
    torch.manual_seed(seed)
    B, L, H, N = len(x), x.shape[1], len(future), len(x) * n
    mu, sd = x.mean(1, keepdims=True), x.std(1, keepdims=True) + 1e-5
    a0, b0 = tok.encode(torch.tensor(np.clip((x - mu) / sd, -5, 5), dtype=torch.float32), half=True)
    st = torch.tensor(_stamps(past.append(future)), dtype=torch.float32)[None]
    rot = m.transformer[0].self_attn.rotary.inv_freq
    ang = torch.outer(torch.arange(L + H).float(), rot).repeat(1, 2)
    cos, sin = ang.cos(), ang.sin()
    K, V = [None] * len(m.transformer), [None] * len(m.transformer)

    def grow(z):
        out = torch.empty(N, z.shape[1], L + H, z.shape[3])
        out[:, :, :L] = z.repeat_interleave(n, 0)
        return out

    def run(ids, lo, hi):
        y = m.embedding(ids) + m.time_emb(st[:, lo:hi])
        for j, ly in enumerate(m.transformer):
            at, z = ly.self_attn, ly.norm1(y)
            q, k, v = (_split(f(z), at) for f in (at.q_proj, at.k_proj, at.v_proj))
            q, k = _rotate(q, cos[lo:hi], sin[lo:hi]), _rotate(k, cos[lo:hi], sin[lo:hi])
            if lo == 0:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                K[j], V[j] = grow(k), grow(v)
            else:
                K[j][:, :, lo:hi], V[j][:, :, lo:hi] = k, v
                o = F.scaled_dot_product_attention(q, K[j][:, :, :hi], V[j][:, :, :hi])
            y = y + at.out_proj(o.transpose(1, 2).reshape(y.shape))
            y = y + ly.ffn(ly.norm2(y))
        return m.norm(y)

    dep = m.dep_layer.cross_attn
    ctx = run([a0, b0], 0, L)
    dk, dv = grow(_split(dep.k_proj(ctx), dep)), grow(_split(dep.v_proj(ctx), dep))
    last, A, C, logits = ctx[:, -1:].repeat_interleave(n, 0), [a0.repeat_interleave(n, 0)], [b0.repeat_interleave(n, 0)], []
    for i in range(H):
        l1 = m.head(last)[:, -1]
        p = _pick(l1) if force is None else force[0][:, i:i + 1]
        q = _split(dep.q_proj(m.embedding.emb_s1(p)), dep)  # the original does not rotate here: a one-token query sits at position 0
        o = F.scaled_dot_product_attention(q, dk[:, :, :L + i], dv[:, :, :L + i]).transpose(1, 2).reshape(N, 1, -1)
        l2 = m.head.cond_forward(m.dep_layer.norm(last + dep.out_proj(o)))[:, -1]
        r = _pick(l2) if force is None else force[1][:, i:i + 1]
        logits.append((l1, l2))
        A.append(p)
        C.append(r)
        if i < H - 1:
            last = run([p, r], L + i, L + i + 1)
            dk[:, :, L + i:L + i + 1], dv[:, :, L + i:L + i + 1] = _split(dep.k_proj(last), dep), _split(dep.v_proj(last), dep)
    if force is not None:
        return logits
    A, C = torch.cat(A, 1), torch.cat(C, 1)
    z = torch.cat([tok.decode([A[j:j + 256], C[j:j + 256]], half=True)[:, L:] for j in range(0, N, 256)])
    return z.numpy().reshape(B, n, H, 6) * sd[:, None] + mu[:, None]
