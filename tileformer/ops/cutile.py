"""Backend cuTile – szkielet do wypełniania po jednym kernelu.

CuTileOps dziedziczy po TorchOps, więc od razu działa cały model: operacja bez
własnego kernela spada na referencję. Żeby podmienić operację:

  1. Napisz kernel (@ct.kernel) w tym pliku albo w tileformer/ops/kernels/.
  2. Nadpisz tu metodę o tej samej nazwie i sygnaturze co w ops/base.py:
     zaalokuj wynik (torch.empty_like / torch.empty na tym samym urządzeniu),
     wywołaj ct.launch(...) i zwróć tensor.
  3. Uruchom test zgodności z referencją:
         uv run pytest tests/test_ops_parity.py -k nazwa_operacji --backend cutile
  4. Na końcu sprawdź cały model:
         uv run tileformer-verify --backend cutile

Sugerowana kolejność (rosnąca trudność):
  add -> silu_mul -> rms_norm -> rope -> embedding -> linear -> attention

W tym pliku celowo nie ma jeszcze żadnego kernela.
"""
from __future__ import annotations

from .torch_ref import TorchOps


class CuTileOps(TorchOps):
    name = "cutile"

    def __init__(self) -> None:
        try:
            import cuda.tile as ct  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "Backend 'cutile' wymaga pakietu cuda-tile: uv sync --extra cutile"
            ) from e
        self.ct = ct

    # Tu nadpisuj operacje. Tensory PyTorch idą do ct.launch bezpośrednio (bez CuPy),
    # a kernel trzeba puścić na strumieniu PyTorch, żeby zachować kolejność z resztą modelu:
    #
    # def add(self, a, b):
    #     out = torch.empty_like(a)
    #     ct.launch(torch.cuda.current_stream(), grid, add_kernel, (a, b, out))
    #     return out
