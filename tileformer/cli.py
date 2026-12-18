"""Czat w terminalu na tym samym silniku co serwer.

    python -m tileformer.cli --model-dir models/Qwen3-0.6B
    python -m tileformer.cli --prompt "Wyjaśnij krótko, czym jest KV cache."
"""
from __future__ import annotations

import argparse
import queue
import sys

from .engine import Engine, Event
from .model import Runner
from .sampler import SamplingParams
from .tokenizer import Tokenizer


def generate(engine: Engine, tokenizer: Tokenizer, messages: list[dict],
             params: SamplingParams, thinking: bool) -> tuple[str, dict | None]:
    q: queue.Queue[Event] = queue.Queue()
    engine.submit(tokenizer.encode_chat(messages, enable_thinking=thinking), params, q.put)
    text = ""
    while True:
        ev = q.get()
        if ev.error:
            print(f"[błąd] {ev.error}")
        print(ev.text, end="", flush=True)
        text += ev.text
        if ev.finish_reason:
            print()
            return text, ev.usage


def main() -> None:
    # Konsola Windows bywa w cp1250/cp852: bez tego polskie znaki i emoji wywracają print().
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/Qwen3-0.6B")
    ap.add_argument("--backend", default="torch", choices=["torch", "cutile"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None, choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--prompt", default=None, help="jedno pytanie zamiast trybu interaktywnego")
    a = ap.parse_args()

    runner = Runner(a.model_dir, a.backend, a.device, a.dtype, n_slots=1, max_ctx=a.max_ctx)
    print(runner.describe())
    tokenizer = Tokenizer(a.model_dir)
    engine = Engine(runner, tokenizer)
    engine.start()
    params = SamplingParams(a.max_tokens, a.temperature, a.top_k, a.top_p, seed=a.seed)

    def stats(u: dict | None) -> None:
        if u:
            print(f"  [{u['prompt_tokens']} + {u['completion_tokens']} tok., "
                  f"TTFT {u['ttft_s']} s, {u['tokens_per_s']} tok./s]")

    if a.prompt:
        _, usage = generate(engine, tokenizer, [{"role": "user", "content": a.prompt}], params, a.thinking)
        stats(usage)
        return

    print("Pusta linia albo Ctrl+D kończy. /reset czyści historię.")
    messages: list[dict] = []
    while True:
        try:
            user = input("\n> ").strip()
        except EOFError:
            break
        if not user:
            break
        if user == "/reset":
            messages.clear()
            continue
        if user == "/quit":
            break
        messages.append({"role": "user", "content": user})
        reply, usage = generate(engine, tokenizer, messages, params, a.thinking)
        messages.append({"role": "assistant", "content": reply})
        stats(usage)


if __name__ == "__main__":
    main()
