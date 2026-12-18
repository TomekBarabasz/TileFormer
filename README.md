# tileformer

Minimalny, ręcznie pisany stos inferencji dla Qwen3 (domyślnie Qwen3-0.6B): pobranie modelu, runner z wymiennymi kernelami, silnik z continuous batching i serwer zgodny z API OpenAI. Około 1100 linii Pythona, bez biblioteki `transformers` w rdzeniu.

## Start

```bash
uv sync                          # środowisko .venv z rdzeniem i narzędziami dev
uv run tileformer-download       # Qwen/Qwen3-0.6B -> models/Qwen3-0.6B
uv run tileformer-verify         # zgodność z transformers na prawdziwych wagach
uv run tileformer-chat           # czat w terminalu
uv run tileformer-serve          # http://127.0.0.1:8000/v1/chat/completions
uv run pytest                    # testy na losowym mini-modelu (CPU, kilka sekund)
```

Wszystkie polecenia przyjmują `--model-dir` (domyślnie `models/Qwen3-0.6B`). Bez uv: `pip install -e . --group dev` (pip 25.1+) i te same polecenia bez `uv run`.

Sprawdzenie, czy PyTorch widzi kartę (ma wypisać wersję z `+cu132` i `True`):

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Na Windows PyPI ma PyTorch tylko na CPU, dlatego `pyproject.toml` kieruje tam `torch` na indeks `https://download.pytorch.org/whl/cu132`. Na Linuksie koło z PyPI ma CUDA od razu.

Zapytanie do serwera (bash):

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Czym jest KV cache?"}],
  "max_tokens": 200, "stream": true
}'
```

To samo w PowerShell (bez streamingu):

```powershell
$body = @{ messages = @(@{ role = "user"; content = "Czym jest KV cache?" }); max_tokens = 200 } | ConvertTo-Json -Depth 5
(Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))).choices[0].message.content
```

Pola: `messages`, `max_tokens`, `temperature`, `top_p`, `top_k`, `stop`, `seed`, `stream`, `chat_template_kwargs` (np. `{"enable_thinking": true}`). Tryb myślenia jest domyślnie wyłączony (`--thinking` go włącza); tekst w `<think>…</think>` nie jest oddzielany od odpowiedzi.

## Stan weryfikacji

Sprawdzone na CPU na losowym mini-modelu w formacie Qwen3 (`tests/make_tiny.py`): logity zgodne z `transformers` do ok. 3e-6 w fp32 dla prefill, decode, chunked prefill i batch decode; generacja w batchu daje ten sam tekst co pojedynczo; serwer i SSE działają.

Nie sprawdzone: prawdziwe wagi Qwen3-0.6B, prawdziwy szablon czatu i uruchomienie na GPU. Pierwszym krokiem po pobraniu modelu powinno być `uv run tileformer-verify`, które porównuje wszystko z `transformers` na prawdziwych plikach.

## Układ

| Plik | Rola |
|---|---|
| `tileformer/download.py` | pobranie plików modelu z Hugging Face |
| `tileformer/ops/base.py` | kontrakt siedmiu operacji: kształty, semantyka |
| `tileformer/ops/torch_ref.py` | referencja w PyTorch |
| `tileformer/ops/cutile.py` | backend cuTile: szkielet, dziedziczy po referencji |
| `tileformer/model.py` | config, wagi, KV cache w slotach, `prefill` i `decode_step` |
| `tileformer/tokenizer.py` | BPE (`tokenizers`), szablon czatu (jinja2), detokenizacja przyrostowa |
| `tileformer/sampler.py` | temperatura, top-k, top-p |
| `tileformer/engine.py` | kolejka, scheduler, pętla kroków, stop strings, metryki |
| `tileformer/server.py` | FastAPI, `/v1/chat/completions`, SSE |
| `tileformer/cli.py` | czat w terminalu |
| `tileformer/verify.py` | porównanie z `transformers` na tych samych wagach |

## Podmiana kernela na cuTile

Model woła wyłącznie operacje z `ops/base.py`: `embedding`, `rms_norm`, `linear`, `silu_mul`, `add`, `rope`, `attention`. `CuTileOps` dziedziczy po `TorchOps`, więc każda operacja bez własnego kernela spada na referencję i cały stos działa od początku.

Instalacja: `uv sync --extra cutile` (bez uv: `pip install -e ".[cutile]"`). CuPy nie jest potrzebne: `ct.launch` przyjmuje tensory PyTorch, a strumień to `torch.cuda.current_stream()`. Wersję kompilatora `tileiras` wyznacza PyTorch, bo przypina metapakiet `cuda-toolkit`; RTX 3060 Ti wymaga 13.2 lub nowszej. Na Linuksie daje to dziś torch 2.16.0 i tileiras 13.2.86. Dolna granica `torch>=2.16` w `pyproject.toml` jest celowa: bez niej uv cofa PyTorch do wersji z CUDA 12, żeby wziąć najnowszy tileiras.

1. Napisz kernel i nadpisz metodę w `tileformer/ops/cutile.py` (ta sama nazwa i sygnatura).
2. `uv run pytest tests/test_ops_parity.py -k rms_norm --backend cutile` – operacja względem referencji.
3. `uv run tileformer-verify --backend cutile` – cały model.
4. `uv run tileformer-serve --backend cutile`

Sugerowana kolejność: `add` → `silu_mul` → `rms_norm` → `rope` → `embedding` → `linear` → `attention`.

`attention` dostaje cały cache warstwy i numery slotów, a nie wycięte K i V. Referencja robi z tego kopię (gather po slotach), kernel może czytać cache bezpośrednio. Ten sam kontrakt obsługuje prefill, chunked prefill i batch decode.

## Pamięć

Qwen3-0.6B: 28 warstw × (K + V) × 8 głów KV × 128 wymiarów × 2 bajty = 112 KB KV cache na token w bf16. Domyślne 8 slotów × 4096 tokenów zajmuje 3,7 GB, do tego wagi (ok. 1,2 GB). Zmiana: `--slots`, `--max-ctx`. Runner wypisuje te liczby przy starcie.

## Co jest uproszczone

- KV cache to stałe sloty: jeden request rezerwuje cały `max_ctx`. Następny krok to bloki z tablicą bloków (PagedAttention).
- Scheduler robi jeden kawałek prefill i jeden batch decode na krok, bez budżetu tokenów.
- Sampler działa wiersz po wierszu na hoście.
- Brak prefix cachingu, reasoning parsera, tool calling.


## Profile kernels
```
ncu -o VecAddProfile --set detailed -k vector_add python examples\vector_add.py
ncu-ui VecAddProfile.ncu-repz
ncu --import VecAddProfile.ncu-repz --print-summary per-kernel
```


