"""Silnik: batching, chunked prefill, stop strings, detokenizacja, serwer."""
import json

import pytest
import torch

from tileformer.engine import Engine
from tileformer.model import Runner
from tileformer.sampler import SamplingParams, sample
from tileformer.tokenizer import StreamDecoder, Tokenizer

PROMPTS = ["Kot śpi na kanapie.", "What is a KV cache? The quick brown fox jumps over the lazy dog.",
           "Zażółć gęślą jaźń. Model liczy tokeny.", "Hello, world!", "Transformer krok po kroku. " * 3]


def run_all(engine, tok, prompts, params):
    """Wrzuca wszystkie requesty naraz i kręci silnikiem do końca (bez wątku)."""
    results = [{"text": "", "finish": None, "usage": None} for _ in prompts]

    def sink_for(i):
        def sink(ev):
            results[i]["text"] += ev.text
            if ev.finish_reason:
                results[i]["finish"], results[i]["usage"] = ev.finish_reason, ev.usage
        return sink

    for i, p in enumerate(prompts):
        engine.submit(tok.encode_chat([{"role": "user", "content": p}], enable_thinking=False), params, sink_for(i))
    while engine.step():
        pass
    return results


@pytest.fixture(scope="module")
def tok(model_dir):
    return Tokenizer(model_dir)


def test_batched_equals_sequential(model_dir, tok, backend_name):
    params = SamplingParams(max_tokens=24, temperature=0.0)
    solo = []
    for p in PROMPTS:                                          # po jednym, cały prompt naraz
        eng = Engine(Runner(model_dir, backend_name, dtype="fp32", n_slots=1, max_ctx=128), tok)
        solo += run_all(eng, tok, [p], params)
    # 5 requestów, 3 sloty (kolejka), prompt w kawałkach po 4 tokeny
    eng = Engine(Runner(model_dir, backend_name, dtype="fp32", n_slots=3, max_ctx=128), tok, prefill_chunk=4)
    batched = run_all(eng, tok, PROMPTS, params)
    for s, b in zip(solo, batched):
        assert s["finish"] in ("stop", "length")
        assert (s["text"], s["finish"]) == (b["text"], b["finish"])
        assert s["usage"]["completion_tokens"] == b["usage"]["completion_tokens"]
    assert sorted(eng.free_slots) == [0, 1, 2] and not eng.active and not eng.waiting


def test_context_limit_and_too_long_prompt(model_dir, tok):
    eng = Engine(Runner(model_dir, dtype="fp32", n_slots=1, max_ctx=40), tok)
    r = run_all(eng, tok, ["Hello, world!"], SamplingParams(max_tokens=1000, temperature=0.0))[0]
    assert r["finish"] in ("stop", "length")
    assert r["usage"]["total_tokens"] <= 40
    r = run_all(eng, tok, ["Hello, world! " * 40], SamplingParams())[0]
    assert r["finish"] == "error"


def test_stop_string(model_dir, tok):
    params = SamplingParams(max_tokens=24, temperature=0.0)
    eng = Engine(Runner(model_dir, dtype="fp32", n_slots=1, max_ctx=128), tok)
    full = run_all(eng, tok, [PROMPTS[1]], params)[0]["text"]
    assert len(full) > 6
    stop = full[4:7]
    cut = full.find(stop)
    r = run_all(eng, tok, [PROMPTS[1]], SamplingParams(max_tokens=24, temperature=0.0, stop=(stop, "\x00nigdy")))[0]
    assert r["text"] == full[:cut] and r["finish"] == "stop"


def test_stream_decoder_utf8(tok):
    text = "Zażółć gęślą jaźń 🙂 koniec"
    ids = tok.encode(text)
    dec, parts = StreamDecoder(tok), []
    for t in ids:
        parts.append(dec.push(t))
    parts.append(dec.flush())
    assert "".join(parts) == text
    assert all("\ufffd" not in p for p in parts)
    # test ma sens tylko wtedy, gdy jakiś znak naprawdę jest rozcięty między tokeny
    assert any("\ufffd" in tok.decode([t]) for t in ids)
    assert "" in parts[:-1]                      # dekoder gdzieś wstrzymał wypis


def test_sampler():
    logits = torch.tensor([2.0, 1.0, 0.5, -1.0, -3.0])
    assert sample(logits, SamplingParams(temperature=0.0)) == 0
    g = torch.Generator().manual_seed(0)
    seen = {sample(logits, SamplingParams(temperature=1.0, top_k=2, top_p=1.0), g) for _ in range(300)}
    assert seen == {0, 1}
    # p = [0.61, 0.22, 0.14, ...]; top_p = 0.7 zostawia dwa pierwsze tokeny
    seen = {sample(logits, SamplingParams(temperature=1.0, top_k=0, top_p=0.7), g) for _ in range(300)}
    assert seen == {0, 1}
    seen = {sample(logits, SamplingParams(temperature=1.0, top_k=0, top_p=0.5), g) for _ in range(100)}
    assert seen == {0}
    a = [sample(logits, SamplingParams(temperature=1.0, top_k=0, top_p=1.0), torch.Generator().manual_seed(7)) for _ in range(5)]
    b = [sample(logits, SamplingParams(temperature=1.0, top_k=0, top_p=1.0), torch.Generator().manual_seed(7)) for _ in range(5)]
    assert a == b


def test_server(model_dir, tok):
    from fastapi.testclient import TestClient
    from tileformer.server import create_app

    eng = Engine(Runner(model_dir, dtype="fp32", n_slots=2, max_ctx=128), tok)
    eng.start()
    try:
        client = TestClient(create_app(eng, tok, "tiny"))
        body = {"messages": [{"role": "user", "content": PROMPTS[1]}], "max_tokens": 16, "temperature": 0}

        r = client.post("/v1/chat/completions", json=body).json()
        text = r["choices"][0]["message"]["content"]
        assert r["choices"][0]["finish_reason"] in ("stop", "length")
        assert r["usage"]["completion_tokens"] <= 16

        streamed, finish, done = "", None, False
        with client.stream("POST", "/v1/chat/completions", json={**body, "stream": True}) as resp:
            assert resp.headers["content-type"].startswith("text/event-stream")
            for line in resp.iter_lines():
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    done = True
                    break
                ch = json.loads(line[6:])["choices"][0]
                streamed += ch["delta"].get("content", "")
                finish = ch["finish_reason"] or finish
        assert done and streamed == text and finish == r["choices"][0]["finish_reason"]

        assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 400
        assert client.get("/v1/models").json()["data"][0]["id"] == "tiny"
        assert client.get("/health").json()["free_slots"] == 2
    finally:
        eng.stop()
