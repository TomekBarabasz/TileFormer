"""Buduje malutki losowy model w formacie Qwen3 (config, safetensors, tokenizer).

Pozwala testować cały stos na CPU w kilka sekund, bez pobierania wag:
    python tests/make_tiny.py /tmp/tiny-qwen3
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

CORPUS = [
    "Kot śpi na kanapie i cicho chrapie.", "Zażółć gęślą jaźń.", "What is a KV cache?",
    "The quick brown fox jumps over the lazy dog.", "Odpowiadaj krótko.", "Model liczy tokeny.",
    "user", "assistant", "system", "Hello, world!", "Transformer krok po kroku.",
] * 20

CHAT_TEMPLATE = (
    "{%- for message in messages %}\n"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}\n"
    "{%- endfor %}\n"
    "{%- if add_generation_prompt %}\n"
    "{{- '<|im_start|>assistant\\n' }}\n"
    "{%- if enable_thinking is defined and enable_thinking is false %}\n"
    "{{- '<think>\\n\\n</think>\\n\\n' }}\n"
    "{%- endif %}\n"
    "{%- endif %}\n"
)


def make_tiny(out: str | Path, seed: int = 0) -> Path:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import Qwen3Config, Qwen3ForCausalLM

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tk.train_from_iterator(CORPUS, trainer)
    tk.add_tokens(["<think>", "</think>"])
    tk.save(str(out / "tokenizer.json"))
    (out / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "chat_template": CHAT_TEMPLATE,
        "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>"}, ensure_ascii=False, indent=1), encoding="utf-8")

    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=tk.get_vocab_size(), hidden_size=64, intermediate_size=160,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=24,
        max_position_embeddings=512, tie_word_embeddings=True,
        eos_token_id=tk.token_to_id("<|im_end|>"), pad_token_id=tk.token_to_id("<|endoftext|>"))
    model = Qwen3ForCausalLM(cfg)
    with torch.no_grad():                       # losowe wagi, żeby test coś znaczył
        for name, p in model.named_parameters():
            if p.ndim == 1:                     # wagi norm: wokół 1
                p.copy_(1.0 + 0.3 * torch.randn_like(p))
            else:
                p.copy_(0.15 * torch.randn_like(p))
    model.save_pretrained(out)
    return out


if __name__ == "__main__":
    print(make_tiny(sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny-qwen3"))
