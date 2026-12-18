from .base import Ops
from .torch_ref import TorchOps


def get_backend(name: str = "torch") -> Ops:
    if name == "torch":
        return TorchOps()
    if name == "cutile":
        from .cutile import CuTileOps
        return CuTileOps()
    raise ValueError(f"Nieznany backend: {name!r} (dostępne: torch, cutile)")


__all__ = ["Ops", "TorchOps", "get_backend"]
