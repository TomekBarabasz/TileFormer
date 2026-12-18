"""Runner modelu: konfiguracja, wagi, KV cache w stałych slotach i przejście w przód.

Silnik widzi tylko dwie metody:

    prefill(slot, tokens, start=0)             -> logity [V] ostatniej pozycji
    decode_step(slots, tokens, positions)      -> logity [B, V]

Obie wołają to samo _forward, które składa model z operacji backendu (ops/).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

from .ops import Ops, get_backend

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_eps: float
    rope_theta: float
    eos_ids: tuple[int, ...]

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> "ModelConfig":
        d = Path(model_dir)
        c = json.loads((d / "config.json").read_text(encoding="utf-8"))
        theta = c.get("rope_theta") or (c.get("rope_parameters") or {}).get("rope_theta", 10000.0)

        eos = c.get("eos_token_id")
        gen = d / "generation_config.json"
        if gen.exists():                              # tu zwykle jest pełna lista tokenów stopu
            eos = json.loads(gen.read_text(encoding="utf-8")).get("eos_token_id", eos)
        if eos is None:
            eos = []
        eos = tuple(eos) if isinstance(eos, list) else (eos,)

        return cls(
            vocab_size=c["vocab_size"],
            hidden_size=c["hidden_size"],
            intermediate_size=c["intermediate_size"],
            num_layers=c["num_hidden_layers"],
            num_heads=c["num_attention_heads"],
            num_kv_heads=c.get("num_key_value_heads") or c["num_attention_heads"],
            head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
            rms_eps=c.get("rms_norm_eps", 1e-6),
            rope_theta=float(theta),
            eos_ids=eos,
        )


@dataclass
class LayerWeights:
    ln1: torch.Tensor       # norma przed atencją        [d]
    wq: torch.Tensor        # [Hq*D, d]
    wk: torch.Tensor        # [Hkv*D, d]
    wv: torch.Tensor        # [Hkv*D, d]
    wo: torch.Tensor        # [d, Hq*D]
    q_norm: torch.Tensor    # QK-norm                    [D]
    k_norm: torch.Tensor    # [D]
    ln2: torch.Tensor       # norma przed MLP            [d]
    w_gate: torch.Tensor    # [d_ff, d]
    w_up: torch.Tensor      # [d_ff, d]
    w_down: torch.Tensor    # [d, d_ff]


def load_weights(model_dir: str | Path, cfg: ModelConfig, device: str, dtype: torch.dtype):
    files = sorted(Path(model_dir).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"Brak plików .safetensors w {model_dir}")
    raw: dict[str, torch.Tensor] = {}
    for f in files:
        raw.update(load_file(str(f)))

    def get(name: str) -> torch.Tensor:
        return raw.pop(name).to(device=device, dtype=dtype)

    embed = get("model.embed_tokens.weight")
    layers = []
    for i in range(cfg.num_layers):
        p = f"model.layers.{i}."
        layers.append(LayerWeights(
            ln1=get(p + "input_layernorm.weight"),
            wq=get(p + "self_attn.q_proj.weight"),
            wk=get(p + "self_attn.k_proj.weight"),
            wv=get(p + "self_attn.v_proj.weight"),
            wo=get(p + "self_attn.o_proj.weight"),
            q_norm=get(p + "self_attn.q_norm.weight"),
            k_norm=get(p + "self_attn.k_norm.weight"),
            ln2=get(p + "post_attention_layernorm.weight"),
            w_gate=get(p + "mlp.gate_proj.weight"),
            w_up=get(p + "mlp.up_proj.weight"),
            w_down=get(p + "mlp.down_proj.weight"),
        ))
    final_norm = get("model.norm.weight")
    # Wspólne embeddingi wejścia i wyjścia: lm_head może nie być zapisany osobno.
    lm_head = get("lm_head.weight") if "lm_head.weight" in raw else embed
    if raw:
        raise ValueError(f"Nieużyte tensory w checkpoincie: {sorted(raw)[:5]} ...")
    return embed, layers, final_norm, lm_head


class Runner:
    def __init__(self, model_dir: str | Path, backend: str | Ops = "torch",
                 device: str | None = None, dtype: str | None = None,
                 n_slots: int = 8, max_ctx: int = 4096) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"PyTorch {torch.__version__} nie widzi CUDA. Na Windows koło z PyPI jest tylko na CPU: "
                "pyproject.toml kieruje torch na indeks cu132, więc uruchom ponownie `uv sync` i sprawdź "
                "`uv run python -c \"import torch; print(torch.__version__, torch.cuda.is_available())\"`.")
        self.dtype = DTYPES[dtype or ("bf16" if self.device.startswith("cuda") else "fp32")]
        self.ops = get_backend(backend) if isinstance(backend, str) else backend
        self.cfg = ModelConfig.from_dir(model_dir)
        self.n_slots, self.max_ctx = n_slots, max_ctx
        c = self.cfg

        self.embed, self.layers, self.final_norm, self.lm_head = load_weights(
            model_dir, c, self.device, self.dtype)

        # Tablica RoPE: kąt = pozycja * theta^(-2i/D), liczona raz dla całego kontekstu.
        inv_freq = 1.0 / (c.rope_theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.float32) / c.head_dim))
        angles = torch.arange(max_ctx, dtype=torch.float32)[:, None] * inv_freq[None, :]
        self.rope_cos = angles.cos().to(self.device, self.dtype)      # [max_ctx, D/2]
        self.rope_sin = angles.sin().to(self.device, self.dtype)

        # KV cache: stałe sloty, jeden na sekwencję.  [L, n_slots, Hkv, max_ctx, D]
        shape = (c.num_layers, n_slots, c.num_kv_heads, max_ctx, c.head_dim)
        self.k_cache = torch.zeros(shape, device=self.device, dtype=self.dtype)
        self.v_cache = torch.zeros(shape, device=self.device, dtype=self.dtype)

    # ---- rozmiary -------------------------------------------------------
    @property
    def kv_bytes_per_token(self) -> int:
        c = self.cfg
        return c.num_layers * 2 * c.num_kv_heads * c.head_dim * self.k_cache.element_size()

    def describe(self) -> str:
        c = self.cfg
        n_params = self.embed.numel() + self.final_norm.numel() + sum(
            sum(t.numel() for t in vars(l).values()) for l in self.layers)
        if self.lm_head is not self.embed:
            n_params += self.lm_head.numel()
        kv = self.k_cache.numel() * self.k_cache.element_size() * 2
        return (f"{c.num_layers} warstw, d={c.hidden_size}, głowy {c.num_heads}/{c.num_kv_heads} x {c.head_dim}, "
                f"{n_params / 1e6:.0f} M parametrów | backend={self.ops.name}, {self.device}, "
                f"{str(self.dtype).split('.')[-1]} | KV: {self.kv_bytes_per_token / 1024:.0f} KB/token, "
                f"{self.n_slots} slotów x {self.max_ctx} = {kv / 2**30:.2f} GB")

    # ---- interfejs dla silnika -----------------------------------------
    @torch.inference_mode()
    def prefill(self, slot: int, tokens: list[int], start: int = 0) -> torch.Tensor:
        """Wpisuje tokeny do slotu od pozycji start. Zwraca logity po ostatnim tokenie [V]."""
        if start + len(tokens) > self.max_ctx:
            raise ValueError("Prompt nie mieści się w max_ctx")
        t = torch.tensor([tokens], device=self.device)
        s = torch.tensor([slot], device=self.device)
        p = torch.tensor([start], device=self.device)
        return self._forward(t, s, p)[0]

    @torch.inference_mode()
    def decode_step(self, slots: list[int], tokens: list[int], positions: list[int]) -> torch.Tensor:
        """Po jednym tokenie dla każdej sekwencji. Zwraca logity [B, V]."""
        t = torch.tensor(tokens, device=self.device)[:, None]
        s = torch.tensor(slots, device=self.device)
        p = torch.tensor(positions, device=self.device)
        return self._forward(t, s, p)

    # ---- przejście w przód ---------------------------------------------
    def _forward(self, tokens: torch.Tensor, slots: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """tokens [B, T], slots [B], pos [B] (pozycja pierwszego tokenu) -> logity [B, V]."""
        ops, c = self.ops, self.cfg
        B, T = tokens.shape
        assert B == 1 or T == 1, "prefill: jedna sekwencja; decode: jeden token na sekwencję"
        N, Hq, Hkv, D = B * T, c.num_heads, c.num_kv_heads, c.head_dim

        positions = (pos[:, None] + torch.arange(T, device=self.device)).reshape(N)   # [N]
        cos, sin = self.rope_cos[positions], self.rope_sin[positions]                 # [N, D/2]

        x = ops.embedding(self.embed, tokens.reshape(N))                              # [N, d]
        for li, w in enumerate(self.layers):
            # --- atencja ---
            h = ops.rms_norm(x, w.ln1, c.rms_eps)
            q = ops.linear(h, w.wq).view(N, Hq, D)
            k = ops.linear(h, w.wk).view(N, Hkv, D)
            v = ops.linear(h, w.wv).view(N, Hkv, D)
            q = ops.rope(ops.rms_norm(q, w.q_norm, c.rms_eps), cos, sin)
            k = ops.rope(ops.rms_norm(k, w.k_norm, c.rms_eps), cos, sin)
            self._store_kv(li, k, v, slots, pos, B, T)
            a = ops.attention(q.view(B, T, Hq, D), self.k_cache[li], self.v_cache[li], slots, pos)
            x = ops.add(x, ops.linear(a.reshape(N, Hq * D), w.wo))
            # --- MLP (SwiGLU) ---
            h = ops.rms_norm(x, w.ln2, c.rms_eps)
            m = ops.silu_mul(ops.linear(h, w.w_gate), ops.linear(h, w.w_up))
            x = ops.add(x, ops.linear(m, w.w_down))

        last = x.view(B, T, -1)[:, -1]                                                # [B, d]
        last = ops.rms_norm(last, self.final_norm, c.rms_eps)
        return ops.linear(last, self.lm_head)                                         # [B, V]

    def _store_kv(self, li: int, k: torch.Tensor, v: torch.Tensor,
                  slots: torch.Tensor, pos: torch.Tensor, B: int, T: int) -> None:
        """Zapis K i V nowych tokenów do cache. k, v: [B*T, Hkv, D]."""
        if B == 1:                                    # prefill: jeden slot, T kolejnych pozycji
            s, p = int(slots[0]), int(pos[0])
            self.k_cache[li, s, :, p:p + T] = k.transpose(0, 1)
            self.v_cache[li, s, :, p:p + T] = v.transpose(0, 1)
        else:                                         # decode: B slotów, po jednej pozycji
            self.k_cache[li][slots, :, pos] = k
            self.v_cache[li][slots, :, pos] = v
