"""Porównanie z implementacją referencyjną (transformers) na tych samych wagach.

    python -m tileformer.verify --model-dir models/Qwen3-0.6B
    python -m tileformer.verify --model-dir models/Qwen3-0.6B --backend cutile

Sprawdza: (1) logity po prefill, (2) logity w kolejnych krokach decode,
(3) chunked prefill, (4) batch decode z sekwencjami różnej długości,
(5) szablon czatu względem tokenizera z transformers.
Uruchamiaj po każdej podmianie kernela.
"""
from __future__ import annotations

import argparse

import torch

from .model import Runner
from .tokenizer import Tokenizer


@torch.inference_mode()
def verify(model_dir: str, backend: str = "torch", device: str | None = None,
           dtype: str | None = "fp32", n_decode: int = 8, verbose: bool = True) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    runner = Runner(model_dir, backend, device, dtype, n_slots=4, max_ctx=256)
    tok = Tokenizer(model_dir)
    ref = AutoModelForCausalLM.from_pretrained(model_dir, dtype=runner.dtype).to(runner.device).eval()
    ref_tok = AutoTokenizer.from_pretrained(model_dir)
    out: dict = {}

    messages = [{"role": "system", "content": "Odpowiadaj krótko."},
                {"role": "user", "content": "Zażółć gęślą jaźń. What is a KV cache?"}]
    for thinking in (False, True):
        ours = tok.render_chat(messages, enable_thinking=thinking)
        theirs = ref_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=thinking)
        out[f"template_thinking_{thinking}"] = ours == theirs
    ids = tok.encode_chat(messages, enable_thinking=False)
    out["tokens_match"] = ids == ref_tok(tok.render_chat(messages, enable_thinking=False),
                                         add_special_tokens=False)["input_ids"]

    # Referencja: jedno pełne przejście po prompt + n_decode tokenów (zachłannie).
    seq = list(ids)
    for _ in range(n_decode):
        logits = ref(torch.tensor([seq], device=runner.device)).logits[0, -1]
        seq.append(int(logits.argmax()))
    ref_logits = ref(torch.tensor([seq], device=runner.device)).logits[0].float()   # [len, V]
    n = len(ids)

    def diff(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a.float() - b).abs().max())

    # (1) prefill
    out["prefill_max_diff"] = diff(runner.prefill(0, ids), ref_logits[n - 1])
    # (2) decode krok po kroku w slocie 0
    d = 0.0
    for i in range(n_decode):
        lg = runner.decode_step([0], [seq[n + i]], [n + i])[0]
        d = max(d, diff(lg, ref_logits[n + i]))
    out["decode_max_diff"] = d
    # (3) chunked prefill w slocie 1 (kawałki po 5 tokenów)
    for s in range(0, n, 5):
        lg = runner.prefill(1, ids[s:s + 5], start=s)
    out["chunked_prefill_max_diff"] = diff(lg, ref_logits[n - 1])
    # (4) batch decode: slot 1 (pełny prompt) i slot 2 (prompt bez 3 ostatnich tokenów)
    runner.prefill(2, ids[:n - 3])
    lg = runner.decode_step([1, 2], [seq[n], ids[n - 3]], [n, n - 3])
    out["batch_decode_max_diff"] = max(diff(lg[0], ref_logits[n]), diff(lg[1], ref_logits[n - 3]))

    out["ref_logit_scale"] = float(ref_logits.abs().max())
    if verbose:
        print(runner.describe())
        for k, v in out.items():
            print(f"  {k:28s} {v if isinstance(v, bool) else format(v, '.3e')}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/Qwen3-0.6B")
    ap.add_argument("--backend", default="torch", choices=["torch", "cutile"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="fp32", choices=["bf16", "fp16", "fp32"],
                    help="fp32 daje najostrzejsze porównanie; bf16 pokazuje szum precyzji")
    a = ap.parse_args()
    verify(a.model_dir, a.backend, a.device, a.dtype)


if __name__ == "__main__":
    main()
