"""Tokenizer, szablon czatu i przyrostowa detokenizacja.

BPE bierzemy z biblioteki `tokenizers` (plik tokenizer.json), szablon czatu
renderujemy sami przez jinja2 z pliku modelu. Własny BPE to osobny etap.
"""
from __future__ import annotations

import json
from pathlib import Path

from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer as HFTokenizer


def _raise(msg: str):
    raise ValueError(msg)


class Tokenizer:
    def __init__(self, model_dir: str | Path) -> None:
        d = Path(model_dir)
        self.tk = HFTokenizer.from_file(str(d / "tokenizer.json"))
        cfg_path = d / "tokenizer_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

        jinja_file = d / "chat_template.jinja"
        template = jinja_file.read_text(encoding="utf-8") if jinja_file.exists() else cfg.get("chat_template")
        if template is None:
            raise FileNotFoundError("Brak szablonu czatu (chat_template.jinja / tokenizer_config.json)")

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
        env.globals["raise_exception"] = _raise
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
        self.template = env.from_string(template)
        # Szablony odwołują się czasem do bos_token / eos_token.
        self.template_vars = {k: v for k, v in cfg.items()
                              if k.endswith("_token") and isinstance(v, str)}

    def encode(self, text: str) -> list[int]:
        return self.tk.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tk.decode(ids, skip_special_tokens=True)

    def token_id(self, token: str) -> int | None:
        return self.tk.token_to_id(token)

    def render_chat(self, messages: list[dict], add_generation_prompt: bool = True, **kwargs) -> str:
        """Lista wiadomości {role, content} -> tekst promptu. kwargs np. enable_thinking=False."""
        return self.template.render(messages=messages, add_generation_prompt=add_generation_prompt,
                                    **self.template_vars, **kwargs)

    def encode_chat(self, messages: list[dict], **kwargs) -> list[int]:
        return self.encode(self.render_chat(messages, **kwargs))


class StreamDecoder:
    """Zamienia strumień tokenów na strumień tekstu.

    Token nie musi kończyć się na granicy znaku: znak UTF-8 potrafi być
    rozcięty między dwa tokeny, a dekoder oddaje wtedy U+FFFD. Dlatego
    dekodujemy okno ostatnich tokenów i wypuszczamy tylko przyrost, który nie
    kończy się urwanym znakiem. Okno (prefix) jest potrzebne, bo dekodowanie
    pojedynczego tokenu gubi np. wiodącą spację.
    """

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tok = tokenizer
        self.ids: list[int] = []
        self.prefix = 0     # początek okna
        self.read = 0       # do tego miejsca tekst został już wypuszczony

    def push(self, token: int) -> str:
        self.ids.append(token)
        return self._emit()

    def flush(self) -> str:
        """Koniec generacji: oddaj wszystko, co zostało (nawet urwany znak)."""
        old = self.tok.decode(self.ids[self.prefix:self.read])
        new = self.tok.decode(self.ids[self.prefix:])
        self.read = self.prefix = len(self.ids)
        return new[len(old):]

    def _emit(self) -> str:
        old = self.tok.decode(self.ids[self.prefix:self.read])
        new = self.tok.decode(self.ids[self.prefix:])
        if len(new) <= len(old) or new.endswith("\ufffd"):
            return ""                                  # znak jeszcze niepełny, czekamy
        self.prefix, self.read = self.read, len(self.ids)
        return new[len(old):]
