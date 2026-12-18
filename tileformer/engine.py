"""Silnik: kolejka requestów, scheduler i pętla kroków w jednym wątku.

Jeden krok silnika (Engine.step):
  1. przyjęcie:  czekające requesty dostają wolne sloty KV,
  2. prefill:    jeden kawałek promptu najstarszego requestu w fazie prefill
                 (chunked prefill: długi prompt nie blokuje pozostałych),
  3. decode:     jeden token dla WSZYSTKICH requestów w fazie generacji naraz
                 (continuous batching: requesty dołączają i odpadają co krok).

Silnik nie wie nic o HTTP. Wynik oddaje przez funkcję `sink(Event)` podaną przy
submit(); serwer i CLI podłączają pod nią własne kolejki.
"""
from __future__ import annotations

import itertools
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import torch

from .model import Runner
from .sampler import SamplingParams, sample
from .tokenizer import StreamDecoder, Tokenizer

WAITING, PREFILL, RUNNING, DONE = "waiting", "prefill", "running", "done"


@dataclass
class Event:
    text: str = ""
    finish_reason: str | None = None      # "stop" | "length" | "cancelled" | "error"
    usage: dict | None = None             # tylko w ostatnim zdarzeniu
    error: str | None = None


class Request:
    def __init__(self, rid: int, prompt: list[int], params: SamplingParams,
                 sink: Callable[[Event], None], tokenizer: Tokenizer) -> None:
        self.id, self.prompt, self.params, self.sink = rid, prompt, params, sink
        self.state = WAITING
        self.slot = -1
        self.n_prefilled = 0
        self.pos = 0                       # pozycja, na którą trafi następny token
        self.last_token = -1
        self.n_out = 0
        self.decoder = StreamDecoder(tokenizer)
        self.pending = ""                  # tekst wstrzymany ze względu na stop strings
        self.cancelled = False
        self.generator = None
        if params.seed is not None:
            self.generator = torch.Generator().manual_seed(params.seed)
        self.t_submit = time.perf_counter()
        self.t_first: float | None = None

    def cancel(self) -> None:
        self.cancelled = True


class Engine:
    def __init__(self, runner: Runner, tokenizer: Tokenizer, prefill_chunk: int = 512) -> None:
        self.runner, self.tok = runner, tokenizer
        self.prefill_chunk = prefill_chunk
        self.eos = set(runner.cfg.eos_ids)
        for name in ("<|im_end|>", "<|endoftext|>"):
            tid = tokenizer.token_id(name)
            if tid is not None:
                self.eos.add(tid)

        self.waiting: deque[Request] = deque()
        self.active: list[Request] = []                    # PREFILL i RUNNING, w kolejności przyjęcia
        self.free_slots = list(range(runner.n_slots))
        self._ids = itertools.count()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = False
        self._thread: threading.Thread | None = None
        self.steps = 0

    # ---- API ------------------------------------------------------------
    def submit(self, prompt: list[int], params: SamplingParams, sink: Callable[[Event], None]) -> Request:
        req = Request(next(self._ids), prompt, params, sink, self.tok)
        if not prompt or len(prompt) >= self.runner.max_ctx:
            req.state = DONE
            sink(Event(finish_reason="error",
                       error=f"Prompt ma {len(prompt)} tokenów, limit kontekstu to {self.runner.max_ctx}"))
            return req
        with self._lock:
            self.waiting.append(req)
        self._wake.set()
        return req

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop = True
        self._wake.set()
        if self._thread:
            self._thread.join()

    def _loop(self) -> None:
        while not self._stop:
            if not self.step():
                self._wake.wait(timeout=0.5)
                self._wake.clear()

    # ---- jeden krok -----------------------------------------------------
    def step(self) -> bool:
        """Wykonuje jeden krok. Zwraca False, jeśli nie było nic do zrobienia."""
        for r in [r for r in self.active if r.cancelled]:
            self._finish(r, "cancelled")
        self._admit()

        worked = False
        pre = next((r for r in self.active if r.state == PREFILL), None)
        if pre is not None:
            chunk = pre.prompt[pre.n_prefilled:pre.n_prefilled + self.prefill_chunk]
            logits = self.runner.prefill(pre.slot, chunk, start=pre.n_prefilled)
            pre.n_prefilled += len(chunk)
            if pre.n_prefilled == len(pre.prompt):         # prompt w cache: pierwszy token
                pre.state, pre.pos = RUNNING, len(pre.prompt)
                self._accept(pre, sample(logits, pre.params, pre.generator))
            worked = True

        running = [r for r in self.active if r.state == RUNNING]
        if running:
            logits = self.runner.decode_step([r.slot for r in running],
                                             [r.last_token for r in running],
                                             [r.pos for r in running])
            for r, row in zip(running, logits):
                r.pos += 1
                self._accept(r, sample(row, r.params, r.generator))
            worked = True

        if worked:
            self.steps += 1
        return worked

    def _admit(self) -> None:
        with self._lock:
            while self.waiting and self.free_slots:
                r = self.waiting.popleft()
                if r.cancelled:
                    r.state = DONE
                    continue
                r.slot, r.state = self.free_slots.pop(0), PREFILL
                self.active.append(r)

    # ---- obsługa nowego tokenu ------------------------------------------
    def _accept(self, r: Request, token: int) -> None:
        if r.t_first is None:
            r.t_first = time.perf_counter()
        if token in self.eos:
            return self._finish(r, "stop")
        r.last_token = token
        r.n_out += 1
        if self._emit_text(r, r.decoder.push(token)):       # trafiony stop string
            return self._finish(r, "stop", flush=False)
        # Limit kontekstu: prompt + odpowiedź <= max_ctx (ten token stoi na pozycji r.pos).
        if r.n_out >= r.params.max_tokens or r.pos + 1 >= self.runner.max_ctx:
            self._finish(r, "length")

    def _emit_text(self, r: Request, text: str) -> bool:
        """Wysyła tekst, pilnując stop strings. Zwraca True, jeśli generację trzeba zakończyć."""
        stops = r.params.stop
        if not stops:
            if text:
                r.sink(Event(text=text))
            return False
        r.pending += text
        cut = min((i for i in (r.pending.find(s) for s in stops) if i >= 0), default=-1)
        if cut >= 0:
            if cut:
                r.sink(Event(text=r.pending[:cut]))
            r.pending = ""
            return True
        # Końcówka mogłaby być początkiem stop stringa: wstrzymaj ją.
        hold = max(len(s) for s in stops) - 1
        safe = len(r.pending) - hold
        if safe > 0:
            r.sink(Event(text=r.pending[:safe]))
            r.pending = r.pending[safe:]
        return False

    def _finish(self, r: Request, reason: str, flush: bool = True) -> None:
        if flush and reason != "cancelled":
            if self._emit_text(r, r.decoder.flush()):
                reason = "stop"
            elif r.pending:
                r.sink(Event(text=r.pending))
        now = time.perf_counter()
        gen_time = now - (r.t_first or now)
        usage = {
            "prompt_tokens": len(r.prompt),
            "completion_tokens": r.n_out,
            "total_tokens": len(r.prompt) + r.n_out,
            "ttft_s": round((r.t_first or now) - r.t_submit, 4),
            "tokens_per_s": round((r.n_out - 1) / gen_time, 2) if r.n_out > 1 and gen_time > 0 else None,
        }
        r.state = DONE
        self.active.remove(r)
        self.free_slots.append(r.slot)
        self.free_slots.sort()
        r.sink(Event(finish_reason=reason, usage=usage))
