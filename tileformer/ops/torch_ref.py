"""Backend referencyjny: każda operacja w kilku liniach PyTorch.

Ma być czytelny i poprawny, nie szybki. Służy jako wzorzec w testach
(tests/test_ops_parity.py) dla każdego kernela pisanego w cuTile.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import Ops, Tensor


class TorchOps(Ops):
    name = "torch"

    def embedding(self, table: Tensor, ids: Tensor) -> Tensor:
        return table[ids]

    def rms_norm(self, x: Tensor, weight: Tensor, eps: float) -> Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        return xf.to(x.dtype) * weight

    def linear(self, x: Tensor, weight: Tensor) -> Tensor:
        return F.linear(x, weight)

    def silu_mul(self, gate: Tensor, up: Tensor) -> Tensor:
        return F.silu(gate) * up

    def add(self, a: Tensor, b: Tensor) -> Tensor:
        return a + b

    def rope(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        cos, sin = cos[:, None, :], sin[:, None, :]
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)

    def attention(self, q: Tensor, k_cache: Tensor, v_cache: Tensor,
                  slots: Tensor, q_pos: Tensor) -> Tensor:
        B, T, Hq, D = q.shape
        Hkv = k_cache.shape[1]
        g = Hq // Hkv
        S = int(q_pos.max()) + T                     # najdalszy widziany klucz + 1
        if B == 1:                                   # widok, bez kopii
            s = int(slots[0])
            k, v = k_cache[s:s + 1, :, :S], v_cache[s:s + 1, :, :S]
        else:                                        # gather po slotach (kopia)
            k, v = k_cache[slots, :, :S], v_cache[slots, :, :S]

        qg = q.permute(0, 2, 1, 3).reshape(B, Hkv, g, T, D)
        scores = torch.einsum("bkgtd,bksd->bkgts", qg, k) * D ** -0.5

        key_pos = torch.arange(S, device=q.device)
        query_pos = q_pos[:, None] + torch.arange(T, device=q.device)   # [B, T]
        visible = key_pos[None, None, :] <= query_pos[:, :, None]       # [B, T, S]
        scores = scores.masked_fill(~visible[:, None, None], float("-inf"))

        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out = torch.einsum("bkgts,bksd->bkgtd", probs, v)
        return out.reshape(B, Hq, T, D).permute(0, 2, 1, 3)
