"""Serwer HTTP zgodny z API OpenAI (tylko /v1/chat/completions).

    python -m tileformer.server --model-dir models/Qwen3-0.6B

HTTP działa w asyncio, silnik w osobnym wątku. Łączy je kolejka asyncio na
każdy request: silnik wrzuca do niej zdarzenia przez call_soon_threadsafe.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, Request as HttpRequest
from fastapi.responses import JSONResponse, StreamingResponse

from .engine import Engine, Event
from .model import Runner
from .sampler import SamplingParams
from .tokenizer import Tokenizer


def _params(body: dict) -> SamplingParams:
    d = SamplingParams()
    stop = body.get("stop") or ()
    if isinstance(stop, str):
        stop = (stop,)
    return SamplingParams(
        max_tokens=int(body.get("max_completion_tokens") or body.get("max_tokens") or d.max_tokens),
        temperature=float(body.get("temperature", d.temperature)),
        top_p=float(body.get("top_p", d.top_p)),
        top_k=int(body.get("top_k", d.top_k)),
        stop=tuple(stop),
        seed=body.get("seed"),
    )


def create_app(engine: Engine, tokenizer: Tokenizer, model_name: str, thinking: bool = False) -> FastAPI:
    app = FastAPI(title="tileformer")

    @app.get("/health")
    async def health():
        return {"status": "ok", "active": len(engine.active), "waiting": len(engine.waiting),
                "free_slots": len(engine.free_slots), "steps": engine.steps}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "tileformer"}]}

    @app.post("/v1/chat/completions")
    async def chat(http: HttpRequest):
        body = await http.json()
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return JSONResponse({"error": {"message": "Pole 'messages' jest wymagane"}}, status_code=400)

        tmpl = {"enable_thinking": thinking, **(body.get("chat_template_kwargs") or {})}
        prompt = tokenizer.encode_chat(messages, **tmpl)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Event] = asyncio.Queue()
        req = engine.submit(prompt, _params(body), lambda ev: loop.call_soon_threadsafe(queue.put_nowait, ev))

        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        base = {"id": cid, "created": int(time.time()), "model": body.get("model") or model_name}

        if not body.get("stream"):
            text, ev = "", None
            while ev is None or ev.finish_reason is None:
                ev = await queue.get()
                text += ev.text
            if ev.finish_reason == "error":
                return JSONResponse({"error": {"message": ev.error}}, status_code=400)
            return {**base, "object": "chat.completion", "usage": ev.usage,
                    "choices": [{"index": 0, "finish_reason": ev.finish_reason,
                                 "message": {"role": "assistant", "content": text}}]}

        async def sse():
            def chunk(delta: dict, finish: str | None = None, **extra) -> str:
                data = {**base, "object": "chat.completion.chunk", **extra,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
            try:
                yield chunk({"role": "assistant", "content": ""})
                while True:
                    ev = await queue.get()
                    if ev.finish_reason == "error":
                        yield f"data: {json.dumps({'error': {'message': ev.error}}, ensure_ascii=False)}\n\n"
                        break
                    if ev.text:
                        yield chunk({"content": ev.text})
                    if ev.finish_reason:
                        yield chunk({}, ev.finish_reason, usage=ev.usage)
                        break
                yield "data: [DONE]\n\n"
            finally:
                req.cancel()        # klient się rozłączył albo skończyliśmy: zwolnij slot

        return StreamingResponse(sse(), media_type="text/event-stream")

    return app


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/Qwen3-0.6B")
    ap.add_argument("--backend", default="torch", choices=["torch", "cutile"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None, choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--slots", type=int, default=8, help="ile sekwencji naraz (sloty KV cache)")
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--thinking", action="store_true", help="domyślnie włącz tryb myślenia Qwen3")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()

    runner = Runner(a.model_dir, a.backend, a.device, a.dtype, a.slots, a.max_ctx)
    print(runner.describe())
    tokenizer = Tokenizer(a.model_dir)
    engine = Engine(runner, tokenizer, a.prefill_chunk)
    engine.start()
    name = Path(a.model_dir).name
    uvicorn.run(create_app(engine, tokenizer, name, a.thinking), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
