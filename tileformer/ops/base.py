"""Kontrakt operacji (kerneli), z których składa się model.

To jest jedyne miejsce styku modelu z kodem liczącym. Runner (model.py) woła
wyłącznie te metody, więc backend można podmieniać po jednej operacji:
TorchOps to referencja, CuTileOps dziedziczy po niej i nadpisuje to, co już
ma własny kernel.

Konwencje:
  * wszystkie tensory leżą na jednym urządzeniu i mają dtype modelu
    (bf16 na GPU, float32 na CPU), indeksy są int64,
  * operacje są czyste: nie trzymają stanu, wagi dostają w argumentach,
  * N = liczba tokenów w wywołaniu (B sekwencji * T tokenów), d = hidden,
    Hq / Hkv = głowy zapytań / głowy K i V (GQA), D = wymiar głowy.
"""
from __future__ import annotations

import torch

Tensor = torch.Tensor


class Ops:
    name = "base"

    def embedding(self, table: Tensor, ids: Tensor) -> Tensor:
        """table [V, d], ids [N] -> [N, d]. Zwykły gather wierszy."""
        raise NotImplementedError

    def rms_norm(self, x: Tensor, weight: Tensor, eps: float) -> Tensor:
        """x [..., n], weight [n] -> [..., n].

        y = x / sqrt(mean(x^2) + eps) * weight, średnia po ostatniej osi.
        Redukcja liczona w float32 (jak w referencji), wynik w dtype x.
        Używane dla d (normy bloku) i dla D (QK-norm na głowach).
        """
        raise NotImplementedError

    def linear(self, x: Tensor, weight: Tensor) -> Tensor:
        """x [N, in], weight [out, in] -> [N, out]. Bez biasu. To jest GEMM."""
        raise NotImplementedError

    def silu_mul(self, gate: Tensor, up: Tensor) -> Tensor:
        """gate, up [N, d_ff] -> silu(gate) * up. Środek SwiGLU."""
        raise NotImplementedError

    def add(self, a: Tensor, b: Tensor) -> Tensor:
        """Połączenie rezydualne: a + b, te same kształty."""
        raise NotImplementedError

    def rope(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        """x [N, H, D], cos / sin [N, D/2] -> [N, H, D].

        Układ połówkowy (jak w transformers): wymiar i jest w parze z i + D/2.
          out[:D/2] = x1 * cos - x2 * sin
          out[D/2:] = x2 * cos + x1 * sin
        """
        raise NotImplementedError

    def attention(self, q: Tensor, k_cache: Tensor, v_cache: Tensor,
                  slots: Tensor, q_pos: Tensor) -> Tensor:
        """Atencja przyczynowa z GQA, czytająca K i V prosto z cache.

        q        [B, T, Hq, D]   zapytania (po QK-norm i RoPE)
        k_cache  [n_slots, Hkv, max_ctx, D]   cache jednej warstwy
        v_cache  [n_slots, Hkv, max_ctx, D]
        slots    [B]   który slot cache należy do której sekwencji
        q_pos    [B]   pozycja bezwzględna pierwszego zapytania sekwencji
        wynik    [B, T, Hq, D]

        Zapytanie t sekwencji b stoi na pozycji p = q_pos[b] + t i widzi klucze
        0..p ze slotu slots[b] (własne K i V runner zapisuje do cache przed
        wywołaniem). Głowa zapytań h korzysta z głowy K/V o numerze
        h // (Hq // Hkv). Skala 1 / sqrt(D).

        Jeden kontrakt obsługuje trzy przypadki:
          prefill          B = 1, T = długość promptu, q_pos = 0
          chunked prefill  B = 1, T = kawałek,         q_pos = początek kawałka
          decode           B = liczba sekwencji, T = 1
        """
        raise NotImplementedError
