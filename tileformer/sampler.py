"""Sampler: logity jednej sekwencji -> numer tokenu.

Kolejność jak w większości silników: temperatura -> top-k -> top-p -> losowanie.
Liczone na hoście w float32, wiersz po wierszu (batch jest mały). Wersja
batchowa albo kernel to późniejsza optymalizacja.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class SamplingParams:
    max_tokens: int = 512
    temperature: float = 0.7      # 0 = zachłannie (argmax)
    top_k: int = 20               # 0 = wyłączone
    top_p: float = 0.8            # 1.0 = wyłączone
    stop: tuple[str, ...] = field(default_factory=tuple)
    seed: int | None = None


def sample(logits: torch.Tensor, p: SamplingParams, generator: torch.Generator | None = None) -> int:
    """logits [V] -> token."""
    if p.temperature <= 0:
        return int(logits.argmax())

    logits = logits.float() / p.temperature

    if 0 < p.top_k < logits.numel():
        kth = torch.topk(logits, p.top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))

    probs = torch.softmax(logits, dim=-1)

    if p.top_p < 1.0:
        sorted_probs, order = torch.sort(probs, descending=True)
        # Zostaw najmniejszy zbiór tokenów o łącznej masie >= top_p:
        # token odpada, jeśli masa PRZED nim już przekracza top_p.
        before = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
        sorted_probs = sorted_probs.masked_fill(before > p.top_p, 0.0)
        probs = torch.zeros_like(probs).scatter_(0, order, sorted_probs)
        probs = probs / probs.sum()

    return int(torch.multinomial(probs, 1, generator=generator))
